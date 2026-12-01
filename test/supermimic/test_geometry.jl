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
