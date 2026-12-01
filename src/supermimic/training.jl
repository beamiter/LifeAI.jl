# Online world-model fitting and analytic actor-critic updates, based on
# HybridRobotics/supermimic learners/{wm_learner,policy_learner}.py (Apache-2.0).
Base.@kwdef struct TrainingConfig
    wm_hidden::Tuple{Vararg{Int}} = (256, 256, 256)
    actor_hidden::Tuple{Vararg{Int}} = (256, 128, 64)
    critic_hidden::Tuple{Vararg{Int}} = (128, 64)
    latent_dim::Int = 32
    goal_frames::Int = 10
    goal_stride::Int = 5
    wm_steps::Int = 7
    horizon::Int = 32
    wm_batch::Int = 64
    actor_batch::Int = 64
    wm_updates::Int = 4
    critic_epochs::Int = 5
    critic_minibatches::Int = 4
    replay_capacity::Int = 50_000
    learning_rate::Float32 = 2f-4
    gamma::Float32 = 0.99f0
    lambda::Float32 = 0.95f0
    action_clip::Float32 = 10f0
    exploration::Float32 = 0.1f0
end

function validate(config::TrainingConfig)
    counts = (config.latent_dim, config.goal_frames, config.goal_stride, config.wm_steps,
        config.horizon, config.wm_batch, config.actor_batch, config.wm_updates,
        config.critic_epochs, config.critic_minibatches, config.replay_capacity)
    all(>(0), counts) || throw(ArgumentError("training dimensions and counts must be positive"))
    all(>(0), (config.wm_hidden..., config.actor_hidden..., config.critic_hidden...)) ||
        throw(ArgumentError("network widths must be positive"))
    config.replay_capacity >= config.wm_steps || throw(ArgumentError("world model window exceeds replay capacity"))
    0f0 < config.gamma < 1f0 && 0f0 <= config.lambda <= 1f0 ||
        throw(ArgumentError("require 0 < gamma < 1 and 0 <= lambda <= 1"))
    isfinite(config.action_clip) && config.action_clip > 0f0 &&
        isfinite(config.exploration) && config.exploration >= 0f0 &&
        isfinite(config.learning_rate) && config.learning_rate > 0f0 ||
        throw(ArgumentError("invalid learning rate, action clip or exploration scale"))
    return config
end

"""Reference clips as Float32 matrices of full generalized state × frame."""
struct MotionLibrary
    clips::Vector{Matrix{Float32}}

    function MotionLibrary(clips::AbstractVector{<:AbstractMatrix})
        isempty(clips) && throw(ArgumentError("at least one reference motion is required"))
        rows = size(first(clips), 1)
        converted = Matrix{Float32}[]
        for clip in clips
            size(clip, 1) == rows && size(clip, 2) >= 2 ||
                throw(DimensionMismatch("each clip must share a state width and have at least two frames"))
            data = Matrix{Float32}(clip)
            rows >= 7 && all(isfinite, data) ||
                throw(ArgumentError("reference clips must contain finite generalized states"))
            rotation = view(data, 4:7, :)
            norms = sqrt.(sum(abs2, rotation; dims=1))
            all(n -> isfinite(n) && n > 1f-6, norms) ||
                throw(ArgumentError("reference clip contains an invalid root quaternion"))
            rotation ./= norms
            push!(converted, data)
        end
        return new(converted)
    end
end

model_state(::GenCoordTask, state) = state
generalized_task(task::GenCoordTask) = task
representation_name(::GenCoordTask) = :gencoord
max_step_reward(task::GenCoordTask) = 5f0 * task.dt

"""Select the state representation used by the world model and policy."""
function representation_task(name::Symbol, task::GenCoordTask)
    name in (:gencoord, Symbol("SuperMimic-GenCoord-G1")) && return task
    name in (:maxcoord, Symbol("SuperMimic-MaxCoord-G1")) && return MaxCoordTask(task)
    throw(ArgumentError("representation must be gencoord, maxcoord or their official G1 task ID"))
end

frame_at(clip::AbstractMatrix, frame) = view(clip, :, min(frame, size(clip, 2)))
frame_at(library::MotionLibrary, clip, frame) = frame_at(library.clips[clip], frame)

function motion_window(library::Vector{Matrix{Float32}}, clips, frames, goal_frames, stride; advance=0)
    data = Array{Float32}(undef, size(first(library), 1), length(clips), goal_frames)
    for (column, (clip, frame)) in enumerate(zip(clips, frames))
        for k in 1:goal_frames
            data[:, column, k] .= frame_at(library[clip], frame + advance + (k - 1) * stride)
        end
    end
    return data
end

struct Trainer{T,R,D,P,O,V}
    task::T
    library::MotionLibrary
    model_clips::Vector{Matrix{Float32}}
    config::TrainingConfig
    rng::R
    replay::ReplayBuffer
    dynamics::D
    policy::P
    actor_optimizer::O
    critic::V
    dynamics_state_moments::RunningMoments
    dynamics_action_moments::RunningMoments
end

function Trainer(task, library::MotionLibrary; config=TrainingConfig(),
                 rng=Random.default_rng(), context_dim::Int=0)
    validate(config)
    size(first(library.clips), 1) == state_dim(generalized_task(task)) ||
        throw(DimensionMismatch("reference state width does not match task"))
    context_dim >= 0 || throw(ArgumentError("context_dim must be nonnegative"))
    model_clips = [model_state(task, clip) for clip in library.clips]
    new_state = first(model_clips)[:, 1:1]
    example = motion_window(library.clips, (1,), (1,), config.goal_frames, config.goal_stride)
    goals = policy_goal(task, new_state, example)
    sensors = size(state_features(task, new_state), 1)
    actions = action_dim(task)
    dynamics = Learner(rng, mimic_mlp(sensors + actions + context_dim, config.wm_hidden, delta_dim(task)),
        Optimisers.Adam(config.learning_rate))
    encoder = mimic_mlp(size(goals.actor, 1), config.actor_hidden, config.latent_dim)
    decoder = mimic_mlp(sensors + config.latent_dim, config.actor_hidden, actions)
    encoder_params, encoder_state = Lux.setup(rng, encoder)
    decoder_params, decoder_state = Lux.setup(rng, decoder)
    params = (encoder=encoder_params, decoder=decoder_params)
    policy = MotionPolicy(encoder, decoder, params, (encoder=encoder_state, decoder=decoder_state),
        RunningMoments(sensors), RunningMoments(size(goals.actor, 1)),
        config.goal_frames, config.goal_stride, config.action_clip, representation_name(task))
    actor_optimizer = Optimisers.setup(Optimisers.OptimiserChain(
        Optimisers.ClipGrad(0.1f0), Optimisers.Adam(config.learning_rate, (0.9f0, 0.95f0))), params)
    critic = Learner(rng, mimic_mlp(sensors + size(goals.critic, 1) + context_dim, config.critic_hidden, 1),
        Optimisers.Adam(config.learning_rate))
    replay = ReplayBuffer(config.replay_capacity, state_dim(task), actions, context_dim)
    return Trainer(task, library, model_clips, config, rng, replay, dynamics, policy, actor_optimizer, critic,
        RunningMoments(sensors), RunningMoments(actions))
end

function predict_state(trainer, state, action, context, parameters=trainer.dynamics.parameters)
    return predict_state(trainer, state, action, context, parameters, state_features(trainer.task, state))
end

function predict_state(trainer, state, action, context, parameters, sensor, predictor=predict)
    task = trainer.task
    features = normalize_features(trainer.dynamics_state_moments, sensor)
    target = normalize_features(trainer.dynamics_action_moments, processed_action(task, action))
    delta = predictor(trainer.dynamics.model, vcat(features, target, context), parameters, trainer.dynamics.state)
    return integrate_state(task, state, delta)
end

# Score the complete autoregressive rollout as one batch. Each transition is
# still weighted equally, and the recurrence is unchanged.
function dynamics_rollout_loss(step, task, states)
    x = states[:, :, 1]
    steps = size(states, 3) - 1
    predictions = Zygote.Buffer(Vector{typeof(x)}(undef, steps))
    for t in 1:steps
        x = step(x, t, state_features(task, x))
        predictions[t] = x
    end
    target = reshape(view(states, :, :, 2:steps+1), size(states, 1), :)
    return dynamics_error(task, hcat(copy(predictions)...), target)
end

# GenCoord's CPU loss is small enough that scoring each step costs less
# than packing the states and splitting their adjoints in the pullback.
function dynamics_rollout_loss(step, task::GenCoordTask, states::Array{T,3}) where {T}
    x = states[:, :, 1]
    steps = size(states, 3) - 1
    loss = zero(T)
    for t in 1:steps
        x = step(x, t, state_features(task, x))
        loss += dynamics_error(task, x, view(states, :, :, t + 1))
    end
    return loss / steps
end

function dynamics_rollout_loss(step, task::MaxCoordTask, states)
    x = states[:, :, 1]
    features = state_features(task, x)
    steps = size(states, 3) - 1
    predictions = Zygote.Buffer(Vector{typeof(x)}(undef, steps))
    predicted_features = Zygote.Buffer(Vector{typeof(features)}(undef, steps))
    for t in 1:steps
        x = step(x, t, features)
        features = state_features(task, x)
        predictions[t] = x
        predicted_features[t] = features
    end
    target, target_features = Zygote.ignore() do
        targets = reshape(view(states, :, :, 2:steps+1), size(states, 1), :)
        targets, state_features(task, targets)
    end
    return _maxcoord_feature_error(task, hcat(copy(predictions)...), target,
        hcat(copy(predicted_features)...), target_features)
end

function world_model_loss(trainer, batch, parameters=trainer.dynamics.parameters)
    return dynamics_rollout_loss(trainer.task, batch.states) do state, t, features
        @views predict_state(trainer, state, batch.actions[:, :, t], batch.context[:, :, t], parameters, features)
    end
end

function fit_world_model!(trainer)
    cfg = trainer.config
    loss = 0f0
    for _ in 1:cfg.wm_updates
        batch = sample_sequences(trainer.rng, trainer.replay, cfg.wm_steps, cfg.wm_batch)
        fit = Zygote.withgradient(p -> world_model_loss(trainer, batch, p), trainer.dynamics.parameters)
        apply_update!(trainer.dynamics, fit.val, only(fit.grad))
        loss += fit.val
    end
    return loss / cfg.wm_updates
end

function imagine(trainer, starts, parameters, trace)
    cfg = trainer.config
    x, previous = starts.state, starts.previous_action
    survival, discount, returns = 1f0, 1f0, 0f0
    value_limit = max_step_reward(trainer.task) / (1f0 - cfg.gamma)
    for t in 1:cfg.horizon+1
        horizon_goal = Zygote.ignore() do
            motion_window(trainer.library.clips, starts.clip, starts.frame, cfg.goal_frames, cfg.goal_stride;
                advance=t - 1)
        end
        sensor = state_features(trainer.task, x)
        goals = policy_goal(trainer.task, x, horizon_goal)
        critic_input = vcat(sensor, goals.critic, starts.context)
        Zygote.ignore() do
            trace.observations[:, :, t] .= critic_input
        end
        if t == cfg.horizon + 1
            critic = trainer.critic
            bootstrap = min.(predict_frozen(critic.model, critic_input, critic.parameters, critic.state), value_limit)
            return mean(returns .+ discount .* survival .* bootstrap)
        end
        action = predict_action(trainer.policy, sensor, goals.actor, parameters)
        x = predict_state(trainer, x, action, starts.context, trainer.dynamics.parameters, sensor, predict_frozen)
        # The upstream runner scores the post-step robot against the active command,
        # then advances the reference clock.
        reference = Zygote.ignore() do
            motion_window(trainer.model_clips, starts.clip, starts.frame, 1, 1; advance=t - 1)[:, :, 1]
        end
        reward, done = tracking_reward(trainer.task, x, reference, action, previous)
        Zygote.ignore() do
            trace.rewards[:, :, t] .= reward
            trace.dones[:, :, t] .= done
        end
        returns = returns .+ discount .* survival .* reward
        survival = survival .* (1f0 .- done)
        discount *= cfg.gamma
        previous = action
    end
end

function gae_targets(values, rewards, dones, gamma, lambda, maximum_value)
    targets = similar(rewards)
    advantage = zeros(Float32, 1, size(rewards, 2))
    for t in reverse(axes(rewards, 3))
        continuation = gamma .* (1f0 .- dones[:, :, t])
        delta = rewards[:, :, t] .+ continuation .* values[:, :, t + 1] .- values[:, :, t]
        advantage = delta .+ (continuation .* lambda) .* advantage
        targets[:, :, t] .= min.(advantage .+ values[:, :, t], maximum_value)
    end
    return targets
end

function fit_critic!(trainer, trace)
    cfg = trainer.config
    width = size(trace.observations, 1)
    all_observations = reshape(trace.observations, width, :)
    values = reshape(predict(trainer.critic, all_observations), 1, cfg.actor_batch, :)
    limit = max_step_reward(trainer.task) / (1f0 - cfg.gamma)
    targets = reshape(gae_targets(values, trace.rewards, trace.dones, cfg.gamma, cfg.lambda, limit), 1, :)
    observations = view(all_observations, :, 1:size(targets, 2))
    samples = axes(targets, 2)
    minibatch_size = cld(length(samples), cfg.critic_minibatches)
    loss, updates = 0f0, 0
    for _ in 1:cfg.critic_epochs
        for indices in Iterators.partition(randperm(trainer.rng, length(samples)), minibatch_size)
            x, y = observations[:, indices], targets[:, indices]
            fit = Zygote.withgradient(trainer.critic.parameters) do parameters
                mean(abs2, predict(trainer.critic.model, x, parameters, trainer.critic.state) .- y)
            end
            apply_update!(trainer.critic, fit.val, only(fit.grad))
            loss += fit.val
            updates += 1
        end
    end
    return loss / updates
end

function fit_policy!(trainer)
    cfg = trainer.config
    starts = sample_starts(trainer.rng, trainer.replay, cfg.actor_batch)
    critic_width = size(trainer.critic.parameters.layer_1.weight, 2)
    trace = (observations=zeros(Float32, critic_width, cfg.actor_batch, cfg.horizon + 1),
        rewards=zeros(Float32, 1, cfg.actor_batch, cfg.horizon),
        dones=zeros(Float32, 1, cfg.actor_batch, cfg.horizon))
    fit = Zygote.withgradient(trainer.policy.parameters) do parameters
        -imagine(trainer, starts, parameters, trace)
    end
    gradient = only(fit.grad)
    norm = sqrt(gradient_energy(gradient))
    isfinite(fit.val) && isfinite(norm) ||
        throw(DomainError((fit.val, norm), "nonfinite SuperMimic actor loss or gradient"))
    if norm > 1f0
        scale_gradient!(gradient, inv(norm))
    end
    Optimisers.update!(trainer.actor_optimizer, trainer.policy.parameters, gradient)
    return (; imagined_return=-fit.val, actor_grad_norm=norm, critic_loss=fit_critic!(trainer, trace))
end

mutable struct Collector{E}
    envs::Vector{E}
    clip::Vector{Int}
    frame::Vector{Int}
    episode_steps::Vector{Int}
    previous_action::Matrix{Float32}
    context::Matrix{Float32}
    max_episode_steps::Int
end

function reset_stream!(collector, trainer, i)
    rng, library = trainer.rng, trainer.library
    clip = rand(rng, eachindex(library.clips))
    frame = rand(rng, 1:size(library.clips[clip], 2)-1)
    reset!(collector.envs[i], frame_at(library, clip, frame))
    collector.clip[i], collector.frame[i] = clip, frame
    collector.episode_steps[i] = 0
    collector.previous_action[:, i] .= 0f0
    return nothing
end

function Collector(envs::AbstractVector, trainer::Trainer; max_episode_steps=500,
                   context=zeros(Float32, size(trainer.replay.context, 1), length(envs)))
    !isempty(envs) && max_episode_steps > 0 ||
        throw(ArgumentError("collection needs environments and a positive episode length"))
    size(context) == (size(trainer.replay.context, 1), length(envs)) ||
        throw(DimensionMismatch("context must be context dimension × environment count"))
    collector = Collector(collect(envs), zeros(Int, length(envs)), zeros(Int, length(envs)),
        zeros(Int, length(envs)), zeros(Float32, action_dim(trainer.task), length(envs)),
        Matrix{Float32}(context), max_episode_steps)
    for i in eachindex(envs)
        reset_stream!(collector, trainer, i)
    end
    return collector
end

"""Collect real simulator transitions and update empirical normalization statistics."""
function collect!(trainer::Trainer, collector::Collector, steps::Int; random_actions=false)
    steps > 0 || throw(ArgumentError("collection steps must be positive"))
    cfg, task, library = trainer.config, trainer.task, trainer.library
    count, completed, discarded, reward_sum = 0, 0, 0, 0f0
    for _ in 1:steps
        generalized = hcat((state(env) for env in collector.envs)...)
        batch = model_state(task, generalized)
        targets = motion_window(library.clips, collector.clip, collector.frame, cfg.goal_frames, cfg.goal_stride)
        features = state_features(task, batch)
        goals = actor_goal(task, batch, targets)
        action = if random_actions
            randn(trainer.rng, Float32, action_dim(task), length(collector.envs)) .* 0.5f0
        else
            predict_action(trainer.policy, features, goals) .+
                cfg.exploration .* randn(trainer.rng, Float32, action_dim(task), length(collector.envs))
        end
        action = clamp.(action, -cfg.action_clip, cfg.action_clip)
        processed = processed_action(task, action)
        update_moments!(trainer.dynamics_state_moments, features)
        update_moments!(trainer.dynamics_action_moments, processed)
        update_moments!(trainer.policy.sensor_moments, features)
        update_moments!(trainer.policy.goal_moments, goals)
        for i in eachindex(collector.envs)
            measured = try
                step!(collector.envs[i], view(processed, :, i))
            catch error
                error isa UnstableSimulation || rethrow()
                # The failed transition ended the stream without a valid next
                # state. The following episode starts a new replay chain.
                delete!(trainer.replay.last_by_stream, i)
                completed += 1
                discarded += 1
                reset_stream!(collector, trainer, i)
                continue
            end
            x = model_state(task, reshape(measured, :, 1))
            clip, frame = collector.clip[i], collector.frame[i]
            reference = trainer.model_clips[clip][:, frame:frame]
            reward, failure = tracking_reward(task, x, reference, action[:, i:i],
                collector.previous_action[:, i:i])
            collector.episode_steps[i] += 1
            done = only(failure) >= 0.5f0 || frame == size(library.clips[clip], 2) ||
                collector.episode_steps[i] >= collector.max_episode_steps
            record!(trainer.replay, view(batch, :, i), vec(x), view(action, :, i),
                view(collector.previous_action, :, i), view(collector.context, :, i),
                clip, frame, done; stream=i)
            count += 1
            reward_sum += only(reward)
            if done
                completed += 1
                reset_stream!(collector, trainer, i)
            else
                collector.frame[i] += 1
                collector.previous_action[:, i] .= view(action, :, i)
            end
        end
    end
    simulation_reward = count == 0 ? nothing : reward_sum / count / generalized_task(task).dt
    return (; transitions=count, episodes=completed, discarded, simulation_reward)
end

"""Collect, fit dynamics on consecutive transitions, then fit the imagined actor and critic."""
function train_iteration!(trainer::Trainer, collector::Collector; collect_steps::Int=16)
    collection = collect!(trainer, collector, collect_steps)
    isempty(sequence_pool(trainer.replay, trainer.config.wm_steps)) && return (; collection, update=nothing)
    wm_loss = fit_world_model!(trainer)
    update = (; wm_loss, fit_policy!(trainer)...)
    return (; collection, update)
end

"""Run deterministic policy actions in a fresh simulation episode and report tracking errors."""
function evaluate_policy!(env, policy::MotionPolicy, library::MotionLibrary; clip::Int=1,
                          start::Int=1, steps::Int=typemax(Int))
    task = env.task
    dynamics_task = representation_task(policy.representation, task)
    last = size(library.clips[clip], 2)
    1 <= start <= last && steps > 0 || throw(ArgumentError("invalid evaluation frame or length"))
    reset!(env, frame_at(library, clip, start))
    previous = zeros(Float32, action_dim(task), 1)
    n, reward_sum, squared_joint_error, root_error = 0, 0f0, 0f0, 0f0
    terminated = false
    for frame in start:start+min(steps, last-start+1)-1
        before = reshape(state(env), :, 1)
        refs = motion_window(library.clips, (clip,), (frame,), policy.goal_frames, policy.goal_stride)
        action = policy_action(policy, task, before, refs)
        after = try
            reshape(step!(env, vec(processed_action(task, action))), :, 1)
        catch error
            error isa UnstableSimulation || rethrow()
            terminated = true
            break
        end
        reward, failure = tracking_reward(dynamics_task, model_state(dynamics_task, after),
            model_state(dynamics_task, refs[:, :, 1]), action, previous)
        reward_sum += only(reward)
        joints = 8:7+task.joints
        squared_joint_error += mean(abs2, after[joints, 1] .- refs[joints, 1, 1])
        root_error += sqrt(sum(abs2, after[1:3, 1] .- refs[1:3, 1, 1]))
        n += 1
        previous = action
        terminated = only(failure) >= 0.5f0
        terminated && break
    end
    n == 0 && return (; steps=n, terminated, mean_reward=nothing, joint_rmse=nothing, root_mean_error=nothing)
    return (; steps=n, terminated, mean_reward=reward_sum / n / task.dt,
        joint_rmse=sqrt(squared_joint_error / n), root_mean_error=root_error / n)
end

"""Save an inference checkpoint using Julia serialization."""
function save_policy(path::AbstractString, policy::MotionPolicy)
    destination = abspath(path)
    mktemp(dirname(destination)) do tmp, io
        serialize(io, (version=1, policy=policy))
        close(io)
        Base.Filesystem.rename(tmp, destination)
    end
    return destination
end

"""Load a trusted inference checkpoint written by `save_policy`."""
function load_policy(path::AbstractString)
    checkpoint = deserialize(path)
    checkpoint isa NamedTuple && hasproperty(checkpoint, :version) && checkpoint.version == 1 &&
        hasproperty(checkpoint, :policy) && checkpoint.policy isa MotionPolicy ||
        throw(ArgumentError("unsupported SuperMimic policy checkpoint"))
    return checkpoint.policy
end
