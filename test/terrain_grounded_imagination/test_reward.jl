using LifeAI: SuperMimic
import Zygote

function _reward_test_context()
    return (; pelvis_q=reshape(Float32[1, 0, 0, 0], 4, 1), torso_q=reshape(Float32[1, 0, 0, 0], 4, 1),
        features=fill(0.75f0, 68, 1), hole=Float32[0.75], foot_p=reshape(Float32[0.4, 0.2, 0.05, 0.7, 0.2, 0.05], 3, 2, 1),
        clearance=fill(0.05f0, 2, 1), min_clearance=fill(0.02f0, 2, 1), foot_v=zeros(Float32, 3, 2, 1),
        unsupported=zeros(Float32, 2, 1), support_deficit=zeros(Float32, 2, 1),
        variance=zeros(Float32, 2, 1), edge_share=zeros(Float32, 2, 1))
end

@testset "TGI 2.5D G1 locomotion reward" begin
    terrain = TerrainFeatures(HeightMap(zeros(Float32, 3, 3), (0, 0), 1f0))
    task = SuperMimic.GenCoordTask(2; joint_upper=Float32[0.01, 1])
    model = GroundedReward(terrain, task, ("waist_roll_joint", "left_shoulder_yaw_joint"))
    state = zeros(Float32, 17, 1)
    state[3] = 0.75f0
    state[4] = 1f0
    context = _reward_test_context()
    action = zeros(Float32, 2, 1)
    command = zeros(Float32, 3, 1)
    step = (; state, next_context=context, forces=zeros(Float32, 3, 2, 1), contact_probability=ones(Float32, 2, 1))
    standing = grounded_reward(model, step, action, action, command)
    @test only(standing.reward) ≈ 0.02f0 * (2f0 + 2f0 + 0.25f0 + 2.5f0)
    @test only(standing.termination) < 1f-3
    state_gradient = only(Zygote.gradient(s -> sum(grounded_reward(model, merge(step, (; state=s)), action, action, command).reward), state))
    @test all(isfinite, state_gradient)

    offset = copy(state)
    offset[8] = 0.05f0
    offset_step = merge(step, (; state=offset))
    wider = GroundedReward(terrain, task, ("waist_roll_joint", "left_shoulder_yaw_joint"); standing_std=Float32[0.1, 0.05])
    pose_gain = grounded_reward(wider, offset_step, action, action, command).reward .-
        grounded_reward(model, offset_step, action, action, command).reward
    @test only(pose_gain) ≈ task.dt * 2.5f0 * (exp(-0.125f0) - exp(-0.5f0))

    state[8:9, 1] .= (0.02f0, -0.01f0)
    state[10] = 0.5f0
    state[16] = 0.3f0
    command[1] = 0.5f0
    moving_ctx = merge(context, (; foot_v=reshape(Float32[0.3, 0, 0, 0.4, 0, 0], 3, 2, 1),
        unsupported=Float32[0.2; 0.1;;], support_deficit=Float32[0.1; 0.2;;],
        edge_share=Float32[0.2; 0.1;;], variance=Float32[0.001; 0.002;;]))
    moving = merge(step, (; next_context=moving_ctx, forces=reshape(Float32[0, 0, 600, 0, 0, 300], 3, 2, 1),
        contact_probability=Float32[0.75; 0.25;;]))
    chosen = Float32[0.2; 0;;]
    objective(a) = only(grounded_reward(model, moving, a, action, command).reward)
    expected = 4.25f0 - 0.01f0 - 0.004f0 - 2f0 * 0.08f0 * 0.7f0 - 0.1f0 * 0.1075f0 + 0.25f0 * 0.25f0 -
        3f0 * 0.3f0 - 0.02f0 - 0.011f0 - 0.5f0 * 0.175f0 - 300f0 * 0.00125f0 - 0.3f0^2 - 1.5f0
    @test objective(chosen) ≈ task.dt * expected
    @test only(Zygote.gradient(objective, chosen)) ≈ reshape(Float32[-0.04, 0], 2, 1) .* task.dt

    tilted = copy(state)
    tilted[4:7, 1] .= (cospi(0.125f0), sinpi(0.125f0), 0f0, 0f0)
    tilted[15] = 0.5f0
    tilted_step = merge(moving, (; state=tilted))
    no_ang_xy = GroundedReward(terrain, task, ("waist_roll_joint", "left_shoulder_yaw_joint");
        config=GroundedRewardConfig(w_body_ang_vel=0f0, w_ang_xy=0f0))
    ang_gain = grounded_reward(no_ang_xy, tilted_step, chosen, action, command).reward .-
        grounded_reward(model, tilted_step, chosen, action, command).reward
    @test only(ang_gain) ≈ task.dt * 0.05f0 * 0.125f0 rtol=1f-4
end

@testset "TGI differentiable soft termination" begin
    map = HeightMap(zeros(Float32, 3, 3), (0, 0), 1f0; lava=Float32[0 0 0; 1 1 1; 1 1 1])
    terrain = TerrainFeatures(map)
    context = merge(_reward_test_context(), (; features=fill(0.3f0, 68, 1), hole=Float32[0.3]))
    tilt = inv(1f0 + exp(-(1f0 - cos(0.7f0)) / 0.03f0))
    expected = 1f0 - tilt * 0.25f0 * 0.8f0 * 0.65f0
    @test only(grounded_soft_termination(terrain, context)) ≈ expected
    clearance_loss(clearance) = only(grounded_soft_termination(terrain, merge(context, (; clearance))))
    derivative = only(Zygote.gradient(clearance_loss, context.clearance))
    @test derivative ≈ -tilt .* reshape(Float32[0.4 * 0.65, 0.7 * 0.8], 2, 1) .* (0.25f0^2 / 0.02f0)
    foot_loss(foot_p) = only(grounded_soft_termination(terrain, merge(context, (; foot_p))))
    dfoot = only(Zygote.gradient(foot_loss, context.foot_p))
    @test dfoot[1, 1, 1] ≈ tilt * 0.25f0 * 0.65f0 * 0.5f0
    plain = grounded_soft_termination(terrain, context; config=GroundedRewardConfig(term_hole=0, lava_clear=0))
    @test only(plain) ≈ 1f0 - tilt * 0.5f0
end
