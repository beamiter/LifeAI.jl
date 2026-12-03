"""Reward weights and fall thresholds from the upstream 2.5D G1 training recipe."""
Base.@kwdef struct GroundedRewardConfig
    w_impact::Float32 = -1f0
    impact_n::Float32 = 450f0
    w_lin::Float32 = 2f0
    std_lin::Float32 = 0.5f0
    w_ang::Float32 = 2f0
    std_ang::Float32 = sqrt(0.5f0)
    w_upright::Float32 = 0.25f0
    std_upright::Float32 = sqrt(0.2f0)
    w_pose::Float32 = 2.5f0
    w_limits::Float32 = -1f0
    w_action_rate::Float32 = -0.1f0
    w_clearance::Float32 = -2f0
    clearance_target::Float32 = 0.1f0
    w_slip::Float32 = -0.1f0
    w_body_ang_vel::Float32 = -0.05f0
    w_gait::Float32 = 0.25f0
    w_foothold::Float32 = -3f0
    w_still::Float32 = -1f0
    w_dev_waist::Float32 = -1f0
    w_dev_hip::Float32 = -1f0
    w_dev_arms::Float32 = -0.1f0
    w_dev_arm_side::Float32 = -1f0
    w_edge::Float32 = -0.5f0
    w_flat::Float32 = -300f0
    w_overspeed::Float32 = -4f0
    w_torso_roll::Float32 = -20f0
    w_torso_roll_rate::Float32 = -1f0
    w_lin_z::Float32 = -0.5f0
    w_ang_xy::Float32 = -0.05f0
    cmd_threshold::Float32 = 0.05f0
    walking_threshold::Float32 = 0.05f0
    term_angle::Float32 = 0.7f0
    term_height::Float32 = 0.3f0
    term_hole::Float32 = 0.3f0
    lava_clear::Float32 = 0.05f0
end

struct GroundedReward{T}
    terrain::T
    task::SuperMimic.GenCoordTask
    config::GroundedRewardConfig
    standing_std::Vector{Float32}
    deviation_weight::Vector{Float32}
    waist_roll::Vector{Float32}
end

"""
    GroundedReward(terrain, task, joint_names; config=GroundedRewardConfig(), standing_std=0.05f0)

Prepare the locomotion objective for the task's joint order, neutral pose, soft
limits and timestep. The standing pose scale may be a scalar or a per-joint vector.
"""
function GroundedReward(terrain::TerrainFeatures, task::SuperMimic.GenCoordTask, joint_names;
    config=GroundedRewardConfig(), standing_std=0.05f0)
    length(joint_names) == task.joints || throw(DimensionMismatch("one name is required for each joint"))
    std = standing_std isa Real ? fill(Float32(standing_std), task.joints) : collect(Float32, standing_std)
    length(std) == task.joints || throw(DimensionMismatch("one standing scale is required for each joint"))
    all(x -> isfinite(x) && x > 0, std) || throw(ArgumentError("standing scales must be finite and positive"))
    weight = Float32[config.w_dev_waist * startswith(n, "waist") + config.w_dev_hip * occursin(r"_hip_(roll|yaw)_joint$", n) +
        config.w_dev_arms * occursin(r"_(shoulder_.*|elbow|wrist_.*)_joint$", n) +
        config.w_dev_arm_side * occursin(r"_shoulder_(roll|yaw)_joint$", n) for n in joint_names]
    return GroundedReward(terrain, task, config, std, weight, Float32[n == "waist_roll_joint" for n in joint_names])
end

"""Differentiable fall probability from pelvis tilt, terrain clearance and lava exposure."""
@views function grounded_soft_termination(terrain::TerrainFeatures, context;
    config=GroundedRewardConfig(), tz=0.02f0, tt=0.03f0)
    rzz = 1 .- 2 .* vec(sum(abs2, context.pelvis_q[2:3, :]; dims=1))
    hb = vec(context.features[1, :])
    alive = NNlib.sigmoid.((rzz .- cos(config.term_angle)) ./ tt) .* NNlib.sigmoid.((hb .- config.term_height) ./ tz)
    if config.term_hole > 0
        alive = alive .* NNlib.sigmoid.((vec(context.hole) .- config.term_hole) ./ tz)
    end
    if config.lava_clear > 0
        lava = terrain_lava(terrain.map, context.foot_p[1:2, :, :])
        foot_fall = lava .* NNlib.sigmoid.((config.lava_clear .- context.clearance) ./ tz)
        alive = alive .* vec(prod(1 .- foot_fall; dims=1))
    end
    return 1 .- alive
end

_reward_sum(x) = vec(sum(x; dims=1))
_reward_sqnorm(x) = vec(sum(abs2, x; dims=1))
_reward_sqrt(x) = ifelse(x > 0, sqrt(ifelse(x > 0, x, one(x))), zero(x))

"""
    grounded_reward(model, step, action, previous_action, command)

Return the per-trajectory `(; reward, termination)` consumed by `imagine_rollout`.
Pass a `grounded_step` result, raw actions in skeleton joint order and `3 × batch`
commands. Rewards use predicted contact loads and are scaled by the task timestep.
"""
@views function grounded_reward(model::GroundedReward, step, action, previous_action, command)
    cfg, task, k = model.config, model.task, step.next_context
    s = _tgi_state_parts(step.state, task.joints)
    contacts = step.contact_probability
    size(command) == (3, size(step.state, 2)) || throw(DimensionMismatch("expected a 3 × batch command"))
    inverse = _tgi_conj(s.q)
    v, w = _tgi_rotate(inverse, s.v), _tgi_rotate(inverse, s.w)
    gravity = SuperMimic._sm_gravity(k.torso_q)
    xy = _reward_sqrt.(_reward_sqnorm(command[1:2, :]))
    speed = xy .+ abs.(command[3, :])
    active, stand = speed .> cfg.cmd_threshold, speed .< cfg.walking_threshold

    lin = exp.(-_reward_sqnorm(command[1:2, :] .- v[1:2, :]) ./ cfg.std_lin^2)
    ang = exp.(-abs2.(command[3, :] .- w[3, :]) ./ cfg.std_ang^2)
    upright = exp.(-_reward_sqnorm(gravity[1:2, :]) ./ cfg.std_upright^2)
    deviation = s.joint .- task.neutral_position
    pose = stand .* exp.(-vec(mean(abs2, deviation ./ model.standing_std; dims=1)))
    limits = _reward_sum(NNlib.relu.(s.joint .- task.joint_upper) .+ NNlib.relu.(task.joint_lower .- s.joint))
    action_rate = _reward_sqnorm(action .- previous_action)
    foot_speed_sq = dropdims(sum(abs2, k.foot_v[1:2, :, :]; dims=1); dims=1)
    clearance = active .* _reward_sum(NNlib.relu.(cfg.clearance_target .- k.min_clearance) .* _reward_sqrt.(foot_speed_sq))
    slip = active .* _reward_sum(foot_speed_sq .* contacts)
    cl, cr = contacts[1, :], contacts[2, :]
    gait = (speed .> 0.2f0) .* (cl .* (1 .- cr) .+ cr .* (1 .- cl) .- 2 .* (1 .- cl) .* (1 .- cr))
    foothold = _reward_sum(contacts .* (k.unsupported .+ k.support_deficit))
    still = stand .* _reward_sum(1 .- contacts)
    edge, flat = _reward_sum(contacts .* k.edge_share), _reward_sum(contacts .* k.variance)
    overspeed = abs2.(NNlib.relu.(sqrt.(_reward_sqnorm(v[1:2, :]) .+ 1f-6) .- Zygote.dropgrad(xy) .- 0.1f0))
    roll_rate = abs2.(w[1, :] .+ _reward_sum(s.jointv .* model.waist_roll))
    force = dropdims(sqrt.(sum(abs2, step.forces; dims=1) .+ 1f-6); dims=1)
    impact = _reward_sum(NNlib.relu.(force .- cfg.impact_n)) ./ 100f0
    regularization = _reward_sum(abs.(deviation) .* model.deviation_weight) .+ cfg.w_edge .* edge .+ cfg.w_flat .* flat .+
        cfg.w_overspeed .* overspeed .+ cfg.w_torso_roll .* abs2.(gravity[2, :]) .+ cfg.w_torso_roll_rate .* roll_rate
    tracking = cfg.w_lin .* lin .+ cfg.w_ang .* ang .+ cfg.w_upright .* upright .+ cfg.w_pose .* pose .+
        cfg.w_lin_z .* abs2.(v[3, :]) .+ cfg.w_ang_xy .* _reward_sqnorm(w[1:2, :]) .+
        cfg.w_body_ang_vel .* _reward_sqnorm(s.w[1:2, :])
    reward = task.dt .* (tracking .+ regularization .+ cfg.w_limits .* limits .+ cfg.w_action_rate .* action_rate .+
        cfg.w_clearance .* clearance .+ cfg.w_slip .* slip .+ cfg.w_gait .* gait .+ cfg.w_foothold .* foothold .+
        cfg.w_still .* still .+ cfg.w_impact .* impact)
    return (; reward, termination=grounded_soft_termination(model.terrain, k; config=cfg))
end
