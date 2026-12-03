# G1 contact and observation conventions from ETH Zürich's 2.5D TGI (MIT),
# revision ac75a3233f4fcdffb9d677be9d7284fb801a7619.

struct GroundedKinematics
    task::SuperMimic.GenCoordTask
    foot_bodies::Vector{Int}
    torso_body::Int
    sole_offsets::Matrix{Float32}
    joint_mask::Matrix{Float32}
end

"""
    GroundedKinematics(task, (left_ankle, right_ankle); torso_body, sole_offsets)

Use LifeAI's hinge skeleton to evaluate the torso, two sole sites and all
world hinge frames. Body indices are one-based. `sole_offsets` has XYZ rows
and left/right columns, expressed in the respective ankle body frames.
"""
function GroundedKinematics(task::SuperMimic.GenCoordTask, foot_bodies::NTuple{2,Integer};
        torso_body::Integer, sole_offsets=Float32[0.04 0.04; 0 0; -0.037 -0.037])
    full_task = SuperMimic.MaxCoordTask(task).generalized
    tree = full_task.skeleton
    all(body -> body in eachindex(tree.parents), (foot_bodies..., torso_body)) ||
        throw(ArgumentError("invalid torso or ankle body index"))
    first(foot_bodies) != last(foot_bodies) || throw(ArgumentError("left and right ankle bodies must differ"))
    size(sole_offsets) == (3, 2) && all(isfinite, sole_offsets) ||
        throw(ArgumentError("sole offsets must be a finite 3 × 2 matrix"))
    all(isfinite, Float32.(sole_offsets)) || throw(ArgumentError("sole offsets exceed Float32 range"))
    joint_mask = zeros(Float32, 2, task.joints)
    for (foot, body) in enumerate(foot_bodies)
        while body != 1
            joint = tree.body_joints[body]
            joint > 0 && (joint_mask[foot, joint] = 1f0)
            body = tree.parents[body]
        end
    end
    return GroundedKinematics(full_task, collect(Int, foot_bodies), Int(torso_body), Matrix{Float32}(sole_offsets), joint_mask)
end

"""World XYZ, scalar-first rotations, site velocities and Jacobian hinge frames."""
@views function contact_kinematics(kinematics::GroundedKinematics, state::AbstractMatrix)
    tree = kinematics.task.skeleton
    b = SuperMimic.body_kinematics(kinematics.task, state)
    feet, hinges = kinematics.foot_bodies, tree.joint_bodies
    foot_q = permutedims(b.quaternion[:, :, feet], (1, 3, 2))
    sole_offset = _tgi_rotate(foot_q, reshape(kinematics.sole_offsets, 3, 2, 1))
    foot_p = permutedims(b.position[:, :, feet], (1, 3, 2)) .+ sole_offset
    foot_v = permutedims(b.linear_velocity[:, :, feet], (1, 3, 2)) .+
        _tgi_cross(permutedims(b.angular_velocity[:, :, feet], (1, 3, 2)), sole_offset)
    hinge_q = permutedims(b.quaternion[:, :, hinges], (1, 3, 2))
    axes = _tgi_rotate(hinge_q, reshape(tree.joint_axes, 3, kinematics.task.joints, 1))
    origins = permutedims(b.position[:, :, hinges], (1, 3, 2)) .+
        _tgi_rotate(hinge_q, reshape(tree.joint_positions, 3, kinematics.task.joints, 1))
    return (; foot_p, foot_q, foot_v, axes, origins, pelvis_p=b.position[:, :, 1], pelvis_q=b.quaternion[:, :, 1],
        torso_p=b.position[:, :, kinematics.torso_body], torso_q=b.quaternion[:, :, kinematics.torso_body])
end

"""State-dependent geometry shared by the world model, critic and rewards."""
function grounded_context(terrain::TerrainFeatures, kinematics::GroundedKinematics, state::AbstractMatrix)
    frames = contact_kinematics(kinematics, state)
    data = world_model_terrain(terrain, frames.pelvis_p, frames.pelvis_q, frames.foot_p, frames.foot_q)
    contact = foot_contact_geometry(terrain, frames.foot_p, frames.foot_q)
    geometry = (; contact..., frames.axes, frames.origins)
    hole = hole_margin(terrain, frames.pelvis_p, frames.pelvis_q)
    sole = sole_terrain_context(terrain, frames.foot_p, frames.foot_q)
    return (; frames..., data..., geometry, hole, sole...)
end

"""Advance the official 2.5D world model from actions in skeleton joint order."""
function grounded_step(model::ImpulseWorldModel, parameters, terrain::TerrainFeatures, kinematics::GroundedKinematics,
        state::AbstractMatrix, action::AbstractMatrix, previous_action::AbstractMatrix, conditioning::AbstractMatrix;
        context=grounded_context(terrain, kinematics, state))
    model.joint_mask == kinematics.joint_mask || throw(ArgumentError("world model and kinematics joint masks differ"))
    target = SuperMimic.processed_action(kinematics.task, action)
    previous_target = SuperMimic.processed_action(kinematics.task, previous_action)
    next = impulse_step(model, parameters, state, context.features, target, previous_target, conditioning, context.geometry)
    next_context = grounded_context(terrain, kinematics, next.state)
    probability = NNlib.sigmoid.(next.contact_logits)
    return (; next..., contact_probability=probability, unsupported=next_context.unsupported, next_context)
end

const ISAAC_G1_JOINT_ORDER = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)

"""Indices for `x_skeleton[to_isaac]` and `x_isaac[to_skeleton]`."""
function g1_joint_permutation(skeleton_names)
    names = collect(String, skeleton_names)
    length(names) == length(ISAAC_G1_JOINT_ORDER) && Set(names) == Set(ISAAC_G1_JOINT_ORDER) ||
        throw(ArgumentError("expected the 29 distinct Unitree G1 hinge names"))
    to_isaac = [findfirst(==(name), names)::Int for name in ISAAC_G1_JOINT_ORDER]
    return (; to_isaac, to_skeleton=invperm(to_isaac))
end

function _g1_neutral_position(name)
    occursin("hip_pitch_joint", name) && return -0.18f0
    occursin("knee_joint", name) && return 0.4f0
    occursin("ankle_pitch_joint", name) && return -0.22f0
    occursin("elbow_joint", name) && return 0.6f0
    occursin("shoulder_pitch_joint", name) && return 0.2f0
    name == "left_shoulder_roll_joint" && return 0.2f0
    name == "right_shoulder_roll_joint" && return -0.2f0
    return 0f0
end

"""Load the official 29-hinge G1 MJCF and return its kinematics and joint order."""
function load_g1_kinematics(xml_path::AbstractString; python=get(ENV, "PYTHON", "python3"),
        neutral_position=nothing, kwargs...)
    skeleton, joint_names = SuperMimic.load_skeleton(xml_path; python, with_joint_names=true,
        tracked_body_names=["pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link"])
    joint_order = g1_joint_permutation(joint_names)
    neutral = neutral_position === nothing ? _g1_neutral_position.(joint_names) : neutral_position
    task = SuperMimic.GenCoordTask(29; skeleton, neutral_position=neutral, kwargs...)
    _, left, right, torso = skeleton.tracked_bodies
    kinematics = GroundedKinematics(task, (left, right); torso_body=torso)
    return (; kinematics, joint_order, joint_names)
end

@views function _grounded_scan(terrain, frames, footholds, xy_drift, z_drift)
    # Grid indices and nearest-cell samples are discrete. Torso Z remains in
    # the differentiated height calculation, including the output clamp.
    heights = Zygote.ignore() do
        feet = reshape(footholds, 2, 2, :)
        batch = size(feet, 3)
        root_p, root_q = reshape(frames.pelvis_p, 3, 1, batch), reshape(frames.pelvis_q, 4, 1, batch)
        torso_p, torso_q = reshape(frames.torso_p, 3, 1, batch), reshape(frames.torso_q, 4, 1, batch)
        world = root_p .+ _tgi_rotate(root_q, cat(feet, zero.(feet[1:1, :, :]); dims=1))
        local_feet = _tgi_rotate(_tgi_conj(torso_q), world .- torso_p)
        drift = reshape(xy_drift, 2, 1, :)
        ax = round.((local_feet[1:1, :, :] .+ drift[1:1, :, :] .+ 0.8f0) ./ 0.05f0)
        ay = round.((local_feet[2:2, :, :] .+ drift[2:2, :, :] .+ 0.5f0) ./ 0.05f0)
        ox = reshape(repeat(-3:3; inner=7), 49, 1, 1)
        oy = reshape(repeat(-3:3; outer=7), 49, 1, 1)
        gx = clamp.(ax .+ ox, 0f0, 32f0) .* 0.05f0 .- 0.8f0
        gy = clamp.(ay .+ oy, 0f0, 20f0) .* 0.05f0 .- 0.5f0
        local_grid = permutedims(cat(gx, gy, zero.(gx); dims=4), (4, 1, 2, 3))
        yaw = reshape(SuperMimic._sm_yaw(frames.torso_q), 4, 1, 1, batch)
        pts = reshape(torso_p, 3, 1, 1, batch) .+ _tgi_rotate(yaw, local_grid)
        terrain_height_nearest(terrain.map, pts[1:2, :, :, :])
    end
    torso_z = reshape(frames.torso_p[3:3, :], 1, 1, :)
    height = torso_z .- heights .- 0.5f0 .+ reshape(z_drift, 1, 1, :)
    return clamp.(reshape(cat(reshape(footholds, 2, 2, :), height; dims=1), 102, :), -1f0, 1f0)
end

"""
    grounded_policy_observation(terrain, kinematics, state, previous_action,
                                command, joint_order; predictor=nothing, ...)

Return `proprio` (99 × batch), `foothold_scan` (102 × batch), and the
concatenated actor input. `previous_action` and `encoder_bias` use skeleton
order. Omitting the Watch Your Step predictor uses the official bootstrap
footholds. Known per-environment sensor drift can be passed explicitly.
"""
function grounded_policy_observation(terrain::TerrainFeatures, kinematics::GroundedKinematics, state::AbstractMatrix,
        previous_action::AbstractMatrix, command::AbstractMatrix, joint_order;
        predictor::Union{Nothing,WatchYourStep.FootholdPredictor}=nothing,
        context=contact_kinematics(kinematics, state), encoder_bias=zero.(previous_action),
        xy_drift=zeros(eltype(state), 2, size(state, 2)), z_drift=zeros(eltype(state), 1, size(state, 2)))
    batch = size(state, 2)
    size(previous_action) == size(encoder_bias) == (29, batch) && size(command) == (3, batch) ||
        throw(DimensionMismatch("invalid G1 policy action, encoder or command dimensions"))
    size(xy_drift) == (2, batch) && size(z_drift) == (1, batch) ||
        throw(DimensionMismatch("invalid G1 sensor drift dimensions"))
    s = _tgi_state_parts(state, 29)
    inverse = _tgi_conj(s.q)
    v, w, g = _tgi_rotate(inverse, s.v), _tgi_rotate(inverse, s.w), SuperMimic._sm_gravity(s.q)
    order = joint_order.to_isaac
    relative = s.joint[order, :] .- kinematics.task.neutral_position[order]
    qd = s.jointv[order, :]
    proprio = vcat(v, 0.2f0 .* w, g, command, relative .+ encoder_bias[order, :], 0.05f0 .* qd,
        clamp.(previous_action[order, :], -10f0, 10f0))
    footholds = Zygote.ignore() do
        predictor === nothing && return repeat(Float32[0, 0.1, 0, -0.1], 1, batch)
        WatchYourStep.predict_footholds(predictor, vcat(v, w, g, command, relative, qd))
    end
    foothold_scan = _grounded_scan(terrain, context, footholds, xy_drift, z_drift)
    return (; proprio, foothold_scan, observation=vcat(proprio, foothold_scan), footholds)
end

"""Privileged critic input with the official order of terrain and state features."""
function grounded_critic_features(terrain::TerrainFeatures, state::AbstractMatrix, context, contacts::AbstractMatrix,
        command::AbstractMatrix, conditioning::AbstractMatrix)
    batch = size(state, 2)
    size(contacts) == (2, batch) && size(command) == (3, batch) && size(conditioning) == (9, batch) ||
        throw(DimensionMismatch("invalid critic contact, command or conditioning dimensions"))
    inverse_yaw = reshape(_tgi_conj(SuperMimic._sm_yaw(context.pelvis_q)), 4, 1, batch)
    feet = _tgi_rotate(inverse_yaw, context.foot_p .- reshape(context.pelvis_p, 3, 1, batch))
    scan = critic_terrain_scan(terrain, context.pelvis_p, context.pelvis_q)
    return vcat(invariant_robot_features(state), context.features, contacts, reshape(feet, 6, batch), command, conditioning, scan)
end
