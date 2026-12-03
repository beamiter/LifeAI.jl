using Random: Xoshiro
using LifeAI: SuperMimic
import Zygote

function tgi_test_skeleton(joints)
    bodies = joints + 1
    parents = [0, 1, 1, fill(1, joints - 2)...]
    xyz = zeros(Float32, 3, bodies)
    xyz[:, 2:3] .= Float32[0 0; 0.1 -0.1; -0.8 -0.8]
    orientation = repeat(Float32[1, 0, 0, 0], 1, bodies)
    axes = repeat(Float32[0, 1, 0], 1, joints)
    pivots = zeros(Float32, 3, joints)
    pivots[1, 1] = 0.02f0
    skeleton = SuperMimic.DifferentiableSkeleton(; parents, body_positions=xyz, body_quaternions=orientation,
        joint_bodies=collect(2:bodies), joint_positions=pivots, joint_axes=axes, tracked_bodies=[1])
    return SuperMimic.GenCoordTask(joints; skeleton)
end

@testset "TGI skeleton and model step" begin
    task = tgi_test_skeleton(2)
    kin = GroundedKinematics(task, (2, 3); torso_body=1)
    @test kin.joint_mask == Float32[1 0; 0 1]
    @test_throws ArgumentError GroundedKinematics(task, (2, 2); torso_body=1)
    state = zeros(Float32, 17, 2)
    state[3, :] .= 0.84f0
    state[4, :] .= 1f0
    state[16, 1] = 1f0
    state[8, 2] = Float32(pi / 2)
    frames = contact_kinematics(kin, state)
    @test frames.foot_p[:, :, 1] ≈ Float32[0.04 0.04; 0.1 -0.1; 0.003 0.003] atol=8f-8
    @test frames.foot_v[:, 1, 1] ≈ Float32[-0.037, 0, -0.02] atol=8f-8
    @test frames.origins[:, 1, 2] ≈ Float32[0.02, 0.1, 0.04] atol=8f-8
    @test frames.axes[:, 1, 2] ≈ Float32[0, 1, 0]
    @test frames.foot_p[:, 1, 2] ≈ Float32[-0.017, 0.1, 0.02] atol=8f-8

    terrain = TerrainFeatures(HeightMap(zeros(Float32, 30, 30), (-1f0, -1f0), 0.1f0))
    context = grounded_context(terrain, kin, state)
    @test context.geometry.gap ≈ reshape(frames.foot_p[3, :, :], 2, :) atol=8f-8
    @test size(context.features) == (68, 2)
    model, parameters = setup_impulse_world_model(Xoshiro(5), kin.joint_mask; hidden=(8,))
    action, conditioning = zeros(Float32, 2, 2), zeros(Float32, 9, 2)
    next = grounded_step(model, parameters, terrain, kin, state, action, action, conditioning; context)
    @test next.state ≈ state
    @test next.unsupported ≈ context.unsupported
    @test size(next.forces) == (3, 2, 2)
    @test all(next.forces[3, :, :] .> 0)

    linear, linear_parameters = setup_impulse_world_model(Xoshiro(5), kin.joint_mask; hidden=())
    linear_parameters.layer_1.weight[1, 16 + 68 + 1] = 0.8f0
    transition(s, a, ap, _) = grounded_step(linear, linear_parameters, terrain, kin, s, a, ap, conditioning)
    reward(step, _, _, _) = (; reward=vec(step.state[1:1, :]), termination=zeros(Float32, 2))
    critic(step, _) = 0.1f0 .* vec(step.state[1:1, :])
    rollout(a) = imagine_rollout((_, _, _) -> a, transition, reward, critic, state, action,
        fill(0.5f0, 2, 2); horizon=2)
    @test !any(rollout(action).events)
    @test rollout(fill(0.1f0, 2, 2)).steps[2].result.state[1, :] ≈ [0.04f0, 0.04f0]
    derivative = Zygote.gradient(a -> rollout(a).loss, action)[1]
    @test all(isfinite, derivative)
    @test all(derivative[1, :] .< 0)
    @test all(iszero, derivative[2, :])
end

@testset "TGI G1 policy and critic feature layout" begin
    task = tgi_test_skeleton(29)
    kin = GroundedKinematics(task, (2, 3); torso_body=1)
    order = g1_joint_permutation(reverse(ISAAC_G1_JOINT_ORDER))
    @test order.to_isaac == order.to_skeleton == collect(29:-1:1)
    @test_throws ArgumentError g1_joint_permutation(ISAAC_G1_JOINT_ORDER[1:end-1])
    state = zeros(Float32, 71, 2)
    state[3, :] .= 0.8f0
    state[4, :] .= 1f0
    state[8:36, :] .= 0.01f0 .* (1:29)
    state[37:42, :] .= Float32[0.5, -0.4, 0.2, 0.3, -0.2, 0.1]
    state[43:71, :] .= 1:29
    command = repeat(Float32[0.5, 0.2, 0.1], 1, 2)
    action = repeat(Float32.(1:29), 1, 2)
    terrain = TerrainFeatures(HeightMap(zeros(Float32, 50, 50), (-1f0, -1f0), 0.05f0))
    obs = grounded_policy_observation(terrain, kin, state, action, command, order)
    @test size(obs.observation) == (201, 2)
    @test obs.proprio[1:12, 1] ≈ Float32[0.5, -0.4, 0.2, 0.06, -0.04, 0.02, 0, 0, -1, 0.5, 0.2, 0.1]
    @test obs.proprio[13:41, 1] ≈ 0.01f0 .* (29:-1:1)
    @test obs.proprio[42:70, 1] ≈ 0.05f0 .* (29:-1:1)
    @test obs.proprio[71:99, 1] ≈ min.(29:-1:1, 10)
    @test obs.foothold_scan[[1, 2, 52, 53], 1] == Float32[0, 0.1, 0, -0.1]
    @test all(≈(0.3f0), obs.foothold_scan[vcat(3:51, 54:102), :])
    lifted(z) = vcat(state[1:2, :], reshape(z, 1, :), state[4:end, :])
    scan_sum(z) = sum(grounded_policy_observation(terrain, kin, lifted(z), action, command, order).foothold_scan)
    @test Zygote.gradient(scan_sum, state[3, :])[1] ≈ Float32[98, 98]

    context = grounded_context(terrain, kin, state)
    conditioning, contacts = zeros(Float32, 9, 2), fill(0.5f0, 2, 2)
    critic = grounded_critic_features(terrain, state, context, contacts, command, conditioning)
    @test size(critic) == (198, 2)
    @test critic[139:140, :] == contacts
    @test critic[147:149, :] == command
    @test all(x -> isapprox(x, 0.05f0; atol=3f-8), critic[159:198, :])
end
