using Test
using Zygote

@testset "SuperMimic maximal-coordinate geometry and hinge IK" begin
    skeleton = DifferentiableSkeleton(parents=[0, 1, 2],
        body_positions=Float32[0 1 0; 0 0 1; 0 0 0],
        body_quaternions=Float32[1 1 1; 0 0 0; 0 0 0; 0 0 0], joint_bodies=[2, 3],
        joint_positions=Float32[0 0; 0 0; 0 0],
        joint_axes=Float32[0 1; 0 0; 1 0])
    generalized = GenCoordTask(2; skeleton)
    task = MaxCoordTask(generalized)
    initial = zeros(Float32, state_dim(generalized), 2)
    initial[3, :] .= 1
    initial[4, :] .= cos(0.2f0)
    initial[6, :] .= sin(0.2f0)
    initial[8, :] .= 0.3f0
    initial[9, :] .= -0.4f0
    initial[10:15, :] .= 0.1f0
    initial[16, :] .= -0.2f0
    initial[17, :] .= 0.3f0
    maximal = model_state(task, initial)
    @test size(maximal) == (39, 2)
    @test generalized_state(task, maximal) ≈ initial atol=1f-6
    @test size(state_features(task, maximal)) == (49, 2)
    @test dynamics_error(task, maximal, maximal) ≈ 0 atol=1f-5
    refs = cat(initial, initial; dims=3)
    @test policy_goal(task, maximal, refs).actor ≈
          policy_goal(generalized, initial, refs).actor atol=1f-6
    action = zeros(Float32, 2, 2)
    gen_reward = first(tracking_reward(generalized, initial, initial, action, action))
    max_reward = first(tracking_reward(task, maximal, maximal, action, action))
    @test gen_reward ≈ max_reward atol=1f-6
    delta = fill(0.01f0, delta_dim(task), 2)
    loss = d -> dynamics_error(task, integrate_state(task, maximal, d), maximal)
    gradient = Zygote.gradient(loss, delta)[1]
    @test all(isfinite, gradient)
    h = 1f-3
    plus, minus = copy(delta), copy(delta)
    plus[4] += h
    minus[4] -= h
    @test gradient[4] ≈ (loss(plus) - loss(minus)) / (2h) rtol=0.03 atol=2f-3
    reward_loss = d -> sum(first(tracking_reward(task,
        integrate_state(task, maximal, d), maximal, action, action)))
    @test all(isfinite, Zygote.gradient(reward_loss, delta)[1])
end

@testset "SuperMimic maximal body and batch axis ordering" begin
    skeleton = DifferentiableSkeleton(; parents=[0, 1, 2],
        body_positions=Float32[0 0.4 0; 0 0 0.3; 0 0 0],
        body_quaternions=Float32[1 1 1; 0 0 0; 0 0 0; 0 0 0],
        joint_bodies=[2, 3], joint_positions=zeros(Float32, 3, 2),
        joint_axes=Float32[0 1; 0 0; 1 0], tracked_bodies=[1, 3])
    task = MaxCoordTask(GenCoordTask(2; skeleton))
    rng = MersenneTwister(973)
    batch = randn(rng, Float32, state_dim(task), 5)
    delta = 0.1f0 .* randn(rng, Float32, delta_dim(task), 5)
    # Every column has independent poses and twists, so axis transpositions
    # cannot hide behind repeated reference frames.
    singles = [batch[:, column:column] for column in axes(batch, 2)]
    @test state_features(task, batch) ≈ hcat(state_features.(Ref(task), singles)...)
    next = integrate_state(task, batch, delta)
    independent = hcat([integrate_state(task, singles[column], delta[:, column:column])
                        for column in axes(batch, 2)]...)
    @test next ≈ independent
    errors = [dynamics_error(task, next[:, column:column], batch[:, column:column])
              for column in axes(batch, 2)]
    @test dynamics_error(task, next, batch) ≈ sum(errors) / length(errors)
    action = zeros(Float32, task.joints, size(batch, 2))
    unchanged = first(tracking_reward(task, batch, batch, action, action))
    reference = copy(batch)
    reference[4:6, :] .+= 10f0  # Body 2 is outside the tracking subset.
    @test first(tracking_reward(task, batch, reference, action, action)) ≈ unchanged
end
