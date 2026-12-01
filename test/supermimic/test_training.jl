using Test
using Random

# A deterministic measured environment isolates the complete learning loop from
# MuJoCo installation and contact solver variance.
mutable struct SuperMimicMeasuredFixture
    task::GenCoordTask
    measured::Vector{Float32}
    actions::Int
    unstable_at::Int
end

SuperMimicMeasuredFixture(task, measured, actions) =
    SuperMimicMeasuredFixture(task, measured, actions, 0)

state(env::SuperMimicMeasuredFixture) = copy(env.measured)
function reset!(env::SuperMimicMeasuredFixture, initial::AbstractVector)
    env.measured .= initial
    return state(env)
end
function step!(env::SuperMimicMeasuredFixture, target)
    env.actions += 1
    env.actions == env.unstable_at && throw(UnstableSimulation(0.0))
    n = env.task.joints
    current = reshape(env.measured, :, 1)
    parts = _sm_parts(env.task, current)
    delta = vcat(zeros(Float32, 6, 1),
        0.3f0 .* (reshape(Float32.(target), n, 1) .- parts.joint) .- 0.05f0 .* parts.jointv)
    env.measured .= vec(integrate_state(env.task, current, delta))
    return state(env)
end

_supermimic_parameter_leaves(x::AbstractArray) = Float32[vec(x)...]
_supermimic_parameter_leaves(x::NamedTuple) =
    reduce(vcat, (_supermimic_parameter_leaves(v) for v in values(x)); init=Float32[])
_supermimic_parameter_leaves(x::Tuple) =
    reduce(vcat, (_supermimic_parameter_leaves(v) for v in x); init=Float32[])
_supermimic_parameter_leaves(x) = Float32[]

function _supermimic_finite_metrics(metrics)
    metrics isa Number && return isfinite(metrics)
    metrics isa NamedTuple && return all(_supermimic_finite_metrics, values(metrics))
    metrics isa AbstractArray && return all(_supermimic_finite_metrics, metrics)
    return true
end

@testset "SuperMimic packs rollout losses without changing their weighting" begin
    skeleton = DifferentiableSkeleton(; parents=[0, 1],
        body_positions=zeros(Float32, 3, 2),
        body_quaternions=Float32[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=zeros(Float32, 3, 1), joint_axes=reshape(Float32[0, 1, 0], 3, 1))
    gen = GenCoordTask(1; skeleton)
    for (task, scalar_quaternions) in ((gen, 4:4), (MaxCoordTask(gen), 7:4:14))
        rng = MersenneTwister(10)
        data = 0.1f0 .* randn(rng, Float32, state_dim(task), 3, 4)
        data[scalar_quaternions, :, :] .+= 1f0
        # A view exercises the batched GenCoord method without needing CUDA.
        states = view(data, :, :, :)
        deltas = randn(rng, Float32, delta_dim(task), 3, 3)
        advance(x, t, factor) = integrate_state(task, x, factor .* deltas[:, :, t])
        packed(factor) = dynamics_rollout_loss(task, states) do x, t, _
            advance(x, t, factor)
        end
        function sequential(factor)
            x, loss = states[:, :, 1], 0f0
            for t in 1:3
                x = advance(x, t, factor)
                loss += dynamics_error(task, x, states[:, :, t + 1])
            end
            return loss / 3
        end
        @test packed(0.25f0) ≈ sequential(0.25f0) rtol=1f-6
        @test only(Zygote.gradient(packed, 0.25f0)) ≈ only(Zygote.gradient(sequential, 0.25f0)) rtol=1f-5
    end
end

@testset "SuperMimic measured collection, training and policy reload" begin
    task = GenCoordTask(2; dt=0.02f0, decimation=2)
    clip = zeros(Float32, state_dim(task), 64)
    clip[3, :] .= 1f0
    clip[4, :] .= 1f0
    for frame in axes(clip, 2)
        time = (frame - 1) * task.dt
        clip[8, frame] = 0.1f0 * sin(time)
        clip[9, frame] = 0.1f0 * cos(time)
        clip[16, frame] = 0.1f0 * cos(time)
        clip[17, frame] = -0.1f0 * sin(time)
    end
    library = MotionLibrary([clip])
    config = TrainingConfig(; wm_hidden=(8,), actor_hidden=(8,), critic_hidden=(8,),
        goal_frames=2, goal_stride=1, wm_steps=2, horizon=2, wm_batch=4,
        actor_batch=4, wm_updates=1, critic_epochs=1, critic_minibatches=1,
        replay_capacity=128)
    trainer = Trainer(task, library; config, rng=MersenneTwister(11))
    env = SuperMimicMeasuredFixture(task, copy(clip[:, 1]), 0)
    collector = Collector([env], trainer)
    collect!(trainer, collector, 16; random_actions=true)
    @test env.actions == 16
    before = copy(_supermimic_parameter_leaves(trainer.policy.parameters))
    dynamics_before = copy(_supermimic_parameter_leaves(trainer.dynamics.parameters))
    critic_before = copy(_supermimic_parameter_leaves(trainer.critic.parameters))
    metrics = train_iteration!(trainer, collector; collect_steps=4)
    @test env.actions == 20
    @test _supermimic_finite_metrics(metrics)
    @test metrics.update !== nothing
    after = _supermimic_parameter_leaves(trainer.policy.parameters)
    @test length(after) == length(before)
    @test all(isfinite, after)
    @test any(after .!= before)
    @test any(_supermimic_parameter_leaves(trainer.dynamics.parameters) .!= dynamics_before)
    @test any(_supermimic_parameter_leaves(trainer.critic.parameters) .!= critic_before)
    references = reshape(clip[:, 2:3], state_dim(task), 1, 2)
    input_state = reshape(clip[:, 1], :, 1)
    action = policy_action(trainer.policy, task, input_state, references)
    @test size(action) == (2, 1)
    @test all(isfinite, action)
    mktempdir() do directory
        path = joinpath(directory, "policy.jls")
        save_policy(path, trainer.policy)
        save_policy(path, trainer.policy)
        restored = load_policy(path)
        @test policy_action(restored, task, input_state, references) == action
        evaluation = evaluate_policy!(env, restored, library; steps=4)
        @test _supermimic_finite_metrics(evaluation)
        @test env.actions == 24
        invalid = joinpath(directory, "unsupported.jls")
        Serialization.serialize(invalid, (; version=2, policy=restored))
        @test_throws ArgumentError load_policy(invalid)
    end
    env.unstable_at = env.actions + 2
    recovery = collect!(trainer, collector, 3; random_actions=true)
    @test recovery.transitions == 2
    @test recovery.discarded == 1
    @test trainer.replay.predecessor[trainer.replay.cursor - 1] == 0
    env.unstable_at = env.actions + 1
    failure = evaluate_policy!(env, trainer.policy, library; steps=4)
    @test failure.terminated && failure.steps == 0 && failure.mean_reward === nothing
end

@testset "SuperMimic maximal-coordinate measured training" begin
    skeleton = DifferentiableSkeleton(; parents=[0, 1],
        body_positions=Float32[0 0; 0 0; 0 0.4],
        body_quaternions=Float32[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=zeros(Float32, 3, 1),
        joint_axes=reshape(Float32[0, 1, 0], 3, 1))
    generalized = GenCoordTask(1; skeleton, dt=0.02f0, decimation=2)
    task = MaxCoordTask(generalized)
    clip = zeros(Float32, state_dim(generalized), 64)
    clip[3, :] .= 1f0
    clip[4, :] .= 1f0
    for frame in axes(clip, 2)
        time = (frame - 1) * generalized.dt
        clip[8, frame] = 0.1f0 * sin(time)
        clip[15, frame] = 0.1f0 * cos(time)
    end
    library = MotionLibrary([clip])
    config = TrainingConfig(; wm_hidden=(8,), actor_hidden=(8,), critic_hidden=(8,),
        latent_dim=4, goal_frames=2, goal_stride=1, wm_steps=2, horizon=2,
        wm_batch=2, actor_batch=2, wm_updates=1, critic_epochs=1,
        critic_minibatches=1, replay_capacity=128)
    trainer = Trainer(task, library; config, rng=MersenneTwister(12))
    env = SuperMimicMeasuredFixture(generalized, copy(clip[:, 1]), 0)
    collector = Collector([env], trainer)
    collect!(trainer, collector, 16; random_actions=true)
    @test size(trainer.replay.state, 1) == 26
    before = copy(_supermimic_parameter_leaves(trainer.policy.parameters))
    metrics = train_iteration!(trainer, collector; collect_steps=4)
    @test metrics.update !== nothing
    @test _supermimic_finite_metrics(metrics)
    @test any(_supermimic_parameter_leaves(trainer.policy.parameters) .!= before)
    references = reshape(clip[:, 2:3], state_dim(generalized), 1, 2)
    action = policy_action(trainer.policy, generalized, reshape(clip[:, 1], :, 1), references)
    @test size(action) == (1, 1)
    @test all(isfinite, action)
    mktempdir() do directory
        path = joinpath(directory, "maxcoord-policy.jls")
        save_policy(path, trainer.policy)
        restored = load_policy(path)
        @test policy_action(restored, generalized, reshape(clip[:, 1], :, 1), references) == action
        evaluation = evaluate_policy!(env, restored, library; steps=4)
        @test _supermimic_finite_metrics(evaluation)
    end
end
