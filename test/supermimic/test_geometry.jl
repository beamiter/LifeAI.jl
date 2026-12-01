using Test
using Zygote

@testset "SuperMimic generalized-coordinate geometry" begin
    task = GenCoordTask(2; dt=0.02f0, decimation=4)
    state0 = zeros(Float32, state_dim(task), 2)
    state0[3, :] .= 1
    state0[4, :] .= 1
    delta = zeros(Float32, delta_dim(task), 2)
    @test integrate_state(task, state0, delta) == state0
    @test dynamics_error(task, state0, state0) == 0
    opposite = copy(state0)
    opposite[4:7, :] .*= -1
    @test dynamics_error(task, state0, opposite) == 0
    delta[7, :] .= 0.2f0
    next = integrate_state(task, state0, delta)
    @test next[8, 1] ≈ task.dt * 0.625f0 * 0.2f0
    @test next[16, 1] ≈ 0.2f0
    @test size(state_features(task, state0)) == (14, 2)
    goal = policy_goal(task, state0, cat(state0, state0; dims=3))
    @test size(goal.actor) == (20, 2)
    @test size(goal.critic) == (26, 2)
    gradient = Zygote.gradient(d -> dynamics_error(task, integrate_state(task, state0, d), state0), delta)[1]
    @test all(isfinite, gradient)
    h = 1f-3
    plus, minus = copy(delta), copy(delta)
    plus[7] += h
    minus[7] -= h
    finite_difference = (dynamics_error(task, integrate_state(task, state0, plus), state0) -
                         dynamics_error(task, integrate_state(task, state0, minus), state0)) / (2h)
    @test gradient[7] ≈ finite_difference rtol=0.02 atol=1f-4
end

@testset "SuperMimic differentiable body geometry" begin
    skeleton = DifferentiableSkeleton(parents=[0, 1],
        body_positions=Float32[0 1; 0 0; 0 0],
        body_quaternions=Float32[1 1; 0 0; 0 0; 0 0], joint_bodies=[2],
        joint_positions=reshape(Float32[1, 0, 0], 3, 1),
        joint_axes=reshape(Float32[0, 0, 1], 3, 1))
    task = GenCoordTask(1; skeleton)
    state0 = zeros(Float32, state_dim(task), 1)
    state0[3] = state0[4] = 1
    state0[8] = Float32(pi / 2)
    state0[15] = 0.2f0
    bodies = body_kinematics(task, state0)
    @test bodies.position[:, 1, 2] ≈ Float32[2, -1, 1] atol=1f-6
    @test bodies.linear_velocity[:, 1, 2] ≈ Float32[0.2, 0, 0] atol=1f-6
    reference = copy(state0)
    reference[8] -= 0.1f0
    action = zeros(Float32, 1, 1)
    loss = s -> sum(first(tracking_reward(task, s, reference, action, action)))
    gradient = Zygote.gradient(loss, state0)[1]
    @test all(isfinite, gradient)
    @test abs(gradient[8]) > 0
    h = 1f-3
    plus, minus = copy(state0), copy(state0)
    plus[8] += h
    minus[8] -= h
    @test gradient[8] ≈ (loss(plus) - loss(minus)) / (2h) rtol=0.03 atol=1f-4
end

@testset "SuperMimic future goal batching" begin
    task = GenCoordTask(2)
    current = zeros(Float32, state_dim(task), 2)
    current[4, :] .= 1f0
    references = repeat(reshape(current, :, 2, 1), 1, 1, 3)
    for frame in 1:3, batch in 1:2
        references[1, batch, frame] = 10frame + batch
        references[8:9, batch, frame] .= Float32[frame, batch]
        references[16:17, batch, frame] .= Float32[-frame, -batch]
    end
    goal = policy_goal(task, current, references)
    @test goal.actor[1:12, 1] == Float32[1, 1, -1, -1, 2, 1, -2, -1, 3, 1, -3, -1]
    @test goal.actor[1:12, 2] == Float32[1, 2, -1, -2, 2, 2, -2, -2, 3, 2, -3, -2]
    @test goal.critic[13:21, 1] == Float32[11, 0, 0, 21, 0, 0, 31, 0, 0]
    for batch in 1:2
        single = policy_goal(task, current[:, batch:batch], references[:, batch:batch, :])
        @test single.actor == goal.actor[:, batch:batch]
        @test single.critic == goal.critic[:, batch:batch]
    end
    gradient = Zygote.gradient(x -> sum(abs2, policy_goal(task, x, references).critic), current)[1]
    @test gradient[1, :] ≈ Float32[-126, -132]
    @test all(isfinite, gradient)
end

@testset "SuperMimic batched quaternion primitives" begin
    geometry = parentmodule(GenCoordTask)
    rotate = getfield(geometry, :_sm_rotate)
    multiply = getfield(geometry, :_sm_qmul)
    # A single root rotation broadcasts over every body for each sample.
    q = reshape(Float32[1, 0, 0, 0, cos(0.2f0), 0, sin(0.2f0), 0], 4, 1, 2)
    vectors = reshape(Float32.(1:18) ./ 10, 3, 3, 2)
    expected = cat([rotate(q[:, :, batch], vectors[:, :, batch]) for batch in 1:2]...; dims=3)
    @test rotate(q, vectors) ≈ expected
    child = repeat(q, 1, 3, 1)
    rotations = multiply(q, child)
    @test size(rotations) == (4, 3, 2)
    gradient = Zygote.gradient(r -> sum(abs2, rotate(r, vectors)), q)[1]
    flat_gradient = Zygote.gradient(q) do r
        sum(sum(abs2, rotate(r[:, :, batch], vectors[:, :, batch])) for batch in 1:2)
    end[1]
    @test gradient ≈ flat_gradient rtol=1f-5 atol=1f-5
    task = GenCoordTask(2)
    state = zeros(Float32, state_dim(task), 2)
    state[4, :] .= 1
    references = repeat(reshape(state, :, 2, 1), 1, 1, 3)
    actor = getfield(geometry, :actor_goal)
    @test actor(task, state, references) == policy_goal(task, state, references).actor
end

@testset "SuperMimic quaternion pullbacks with broadcast roots" begin
    primitives = LifeAI.SuperMimic
    rng = MersenneTwister(882)
    # Nonunit inputs exercise the polynomial rotation derivative before the
    # normalization boundary, and singleton roots exercise broadcast reduction.
    root = randn(rng, Float64, 4, 1, 3)
    bodies = randn(rng, Float64, 4, 5, 3)
    vector = randn(rng, Float64, 3, 5, 3)
    h = 1e-6
    for (f, a, b) in ((primitives._sm_qmul, root, bodies),
                      (primitives._sm_rotate, root, vector),
                      (primitives._sm_cross, vector[:, 1:1, :], vector))
        weight = randn(rng, Float64, size(f(a, b))...)
        da, db = randn(rng, Float64, size(a)...), randn(rng, Float64, size(b)...)
        objective(a, b) = sum(f(a, b) .* weight)
        ga, gb = Zygote.gradient(objective, a, b)
        derivative = sum(ga .* da) + sum(gb .* db)
        difference = (objective(a .+ h .* da, b .+ h .* db) -
                      objective(a .- h .* da, b .- h .* db)) / (2h)
        @test size(ga) == size(a) && size(gb) == size(b)
        @test derivative ≈ difference rtol=1e-7 atol=1e-7
    end
    for f in (primitives._sm_rot6, primitives._sm_gravity,
              primitives._sm_conj, primitives._sm_unitquat)
        weight = randn(rng, Float64, size(f(bodies))...)
        direction = randn(rng, Float64, size(bodies)...)
        objective(q) = sum(f(q) .* weight)
        gradient = only(Zygote.gradient(objective, bodies))
        difference = (objective(bodies .+ h .* direction) -
                      objective(bodies .- h .* direction)) / (2h)
        @test sum(gradient .* direction) ≈ difference rtol=1e-7 atol=1e-7
    end
end

@testset "SuperMimic quaternion exponential near zero" begin
    primitives = LifeAI.SuperMimic
    rng = MersenneTwister(883)
    q = randn(rng, Float64, 4, 3)
    weight = randn(rng, Float64, 4, 3)
    direction = randn(rng, Float64, 3, 3)
    for scale in (0.0, 1e-6, 0.2)
        omega = scale .* randn(rng, Float64, 3, 3)
        objective(w) = sum(primitives._sm_integrate_quat(q, w, 0.02) .* weight)
        gradient = only(Zygote.gradient(objective, omega))
        h = 1e-6
        difference = (objective(omega .+ h .* direction) -
                      objective(omega .- h .* direction)) / (2h)
        @test sum(gradient .* direction) ≈ difference rtol=1e-6 atol=1e-8
    end
end
