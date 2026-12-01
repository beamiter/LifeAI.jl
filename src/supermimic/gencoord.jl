# Generalized-coordinate geometry adapted from HybridRobotics/supermimic,
# representations.py (Apache-2.0), revision 5fb92297ab4fe3d86629d9f0c635334791bb0d5f.
# Arrays use features × batch. Quaternions use MuJoCo's w,x,y,z convention.

"""A topologically ordered floating-base tree with one hinge per child body."""
struct DifferentiableSkeleton
    parents::Vector{Int}
    body_positions::Matrix{Float32}
    body_quaternions::Matrix{Float32}
    joint_bodies::Vector{Int}
    joint_positions::Matrix{Float32}
    joint_axes::Matrix{Float32}
    tracked_bodies::Vector{Int}
    body_joints::Vector{Int}
end

function DifferentiableSkeleton(; parents, body_positions, body_quaternions,
                               joint_bodies, joint_positions, joint_axes,
                               tracked_bodies=collect(eachindex(parents)))
    count = length(parents)
    count > 0 && parents[1] == 0 || throw(ArgumentError("first body must be floating root"))
    all(0 < parents[i] < i for i in 2:count) ||
        throw(ArgumentError("bodies must be topologically ordered below one root"))
    size(body_positions) == (3, count) && size(body_quaternions) == (4, count) ||
        throw(DimensionMismatch("invalid body transforms"))
    size(joint_positions) == size(joint_axes) == (3, length(joint_bodies)) ||
        throw(DimensionMismatch("invalid joint geometry"))
    length(unique(joint_bodies)) == length(joint_bodies) ||
        throw(ArgumentError("only one hinge joint per body is supported"))
    all(1 < i <= count for i in joint_bodies) || throw(ArgumentError("invalid joint body"))
    !isempty(tracked_bodies) && first(tracked_bodies) == 1 &&
        all(1 <= i <= count for i in tracked_bodies) ||
        throw(ArgumentError("tracked bodies must begin with the root"))
    body_joints = [something(findfirst(==(i), joint_bodies), 0) for i in 1:count]
    return DifferentiableSkeleton(Int.(parents), Float32.(body_positions),
        Float32.(body_quaternions), Int.(joint_bodies), Float32.(joint_positions),
        Float32.(joint_axes), Int.(tracked_bodies), body_joints)
end

struct GenCoordTask
    joints::Int
    dt::Float32
    decimation::Int
    action_scale::Vector{Float32}
    neutral_position::Vector{Float32}
    joint_lower::Vector{Float32}
    joint_upper::Vector{Float32}
    height_threshold::Float32
    orientation_threshold::Float32
    termination_softness::Float32
    skeleton::Union{Nothing,DifferentiableSkeleton}
end

function GenCoordTask(joints::Integer; dt=0.02f0, decimation=4,
                      action_scale=fill(0.25f0, joints),
                      neutral_position=zeros(Float32, joints),
                      joint_lower=fill(-Inf32, joints), joint_upper=fill(Inf32, joints),
                      height_threshold=0.25f0, orientation_threshold=0.8f0,
                      termination_softness=0.05f0, skeleton=nothing)
    joints > 0 || throw(ArgumentError("joints must be positive"))
    dt > 0 && decimation > 0 || throw(ArgumentError("dt and decimation must be positive"))
    height_threshold > 0 && orientation_threshold > 0 && termination_softness > 0 ||
        throw(ArgumentError("termination thresholds and softness must be positive"))
    scale = action_scale isa Number ? fill(Float32(action_scale), joints) : Float32.(action_scale)
    neutral, lower, upper = Float32.(neutral_position), Float32.(joint_lower), Float32.(joint_upper)
    all(length(x) == joints for x in (scale, neutral, lower, upper)) ||
        throw(DimensionMismatch("joint configuration must have $joints entries"))
    all(lower .<= upper) || throw(ArgumentError("joint lower limits exceed upper limits"))
    skeleton === nothing || length(skeleton.joint_bodies) == joints ||
        throw(DimensionMismatch("skeleton joints do not match task"))
    return GenCoordTask(Int(joints), Float32(dt), Int(decimation), scale, neutral,
                        lower, upper, Float32(height_threshold),
                        Float32(orientation_threshold), Float32(termination_softness), skeleton)
end

state_dim(task::GenCoordTask) = 13 + 2task.joints
action_dim(task::GenCoordTask) = task.joints
delta_dim(task::GenCoordTask) = 6 + task.joints

_sm_cross(a, b) = vcat(a[2:2, :] .* b[3:3, :] .- a[3:3, :] .* b[2:2, :],
                       a[3:3, :] .* b[1:1, :] .- a[1:1, :] .* b[3:3, :],
                       a[1:1, :] .* b[2:2, :] .- a[2:2, :] .* b[1:1, :])
_sm_unitquat(q) = q ./ sqrt.(sum(abs2, q; dims=1) .+ eps(eltype(q))^2)
_sm_conj(q) = vcat(q[1:1, :], .-q[2:4, :])
function _sm_qmul(a, b)
    av, bv = a[2:4, :], b[2:4, :]
    return vcat(a[1:1, :] .* b[1:1, :] .- sum(av .* bv; dims=1),
                a[1:1, :] .* bv .+ b[1:1, :] .* av .+ _sm_cross(av, bv))
end
function _sm_rotate(q, v)
    t = 2 .* _sm_cross(q[2:4, :], v)
    return v .+ q[1:1, :] .* t .+ _sm_cross(q[2:4, :], t)
end
function _sm_integrate_quat(q, omega, dt)
    half = omega .* (dt / 2)
    angle = sqrt.(sum(abs2, half; dims=1) .+ eps(eltype(q))^2)
    dq = vcat(cos.(angle), half .* (sin.(angle) ./ angle))
    return _sm_unitquat(_sm_qmul(dq, q))
end
_sm_gravity(q) = vcat(2 .* (q[1:1, :] .* q[3:3, :] .- q[2:2, :] .* q[4:4, :]),
                         .-2 .* (q[1:1, :] .* q[2:2, :] .+ q[3:3, :] .* q[4:4, :]),
                         2 .* (q[2:2, :].^2 .+ q[3:3, :].^2) .- 1)
function _sm_parts(task, state)
    n = task.joints
    return (p=state[1:3, :], q=_sm_unitquat(state[4:7, :]),
            joint=state[8:7+n, :], v=state[8+n:10+n, :],
            w=state[11+n:13+n, :], jointv=state[14+n:13+2n, :])
end

"""Differentiable body positions and spatial velocities from full root/joint state."""
function body_kinematics(task::GenCoordTask, state)
    tree = task.skeleton
    tree === nothing && throw(ArgumentError("task has no differentiable skeleton"))
    s = _sm_parts(task, state)
    poses = ((p=s.p, q=s.q, v=s.v, w=s.w),)
    for body in 2:length(tree.parents)
        parent = poses[tree.parents[body]]
        offset = tree.body_positions[:, body:body]
        rotation = tree.body_quaternions[:, body:body] .+ zero.(s.q)
        joint = tree.body_joints[body]
        baseq = _sm_qmul(parent.q, rotation)
        basep = parent.p .+ _sm_rotate(parent.q, offset .+ zero.(s.p))
        if joint == 0
            p, q = basep, baseq
            w = parent.w
            v = parent.v .+ _sm_cross(parent.w, p .- parent.p)
        else
            axis = tree.joint_axes[:, joint:joint] .+ zero.(s.p)
            pivot = tree.joint_positions[:, joint:joint] .+ zero.(s.p)
            angle = s.joint[joint:joint, :]
            hinge = vcat(cos.(angle ./ 2), axis .* sin.(angle ./ 2))
            q = _sm_qmul(baseq, hinge)
            p = basep .+ _sm_rotate(baseq, pivot .- _sm_rotate(hinge, pivot))
            wpivot = basep .+ _sm_rotate(baseq, pivot)
            dw = _sm_rotate(baseq, axis) .* s.jointv[joint:joint, :]
            w = parent.w .+ dw
            v = parent.v .+ _sm_cross(parent.w, p .- parent.p) .+
                _sm_cross(dw, p .- wpivot)
        end
        poses = (poses..., (p=p, q=q, v=v, w=w))
    end
    return (position=cat([poses[i].p for i in tree.tracked_bodies]...; dims=3),
            quaternion=cat([poses[i].q for i in tree.tracked_bodies]...; dims=3),
            linear_velocity=cat([poses[i].v for i in tree.tracked_bodies]...; dims=3),
            angular_velocity=cat([poses[i].w for i in tree.tracked_bodies]...; dims=3))
end

function state_features(task::GenCoordTask, state)
    s = _sm_parts(task, state)
    qi = _sm_conj(s.q)
    return vcat(s.p[3:3, :], _sm_gravity(s.q), _sm_rotate(qi, s.v),
                _sm_rotate(qi, s.w), s.joint, s.jointv)
end

processed_action(task::GenCoordTask, action) =
    action .* task.action_scale .+ task.neutral_position

function integrate_state(task::GenCoordTask, state, delta)
    s = _sm_parts(task, state)
    dv = _sm_rotate(s.q, delta[1:3, :])
    dw = _sm_rotate(s.q, delta[4:6, :])
    dj = delta[7:6+task.joints, :]
    c = Float32(task.decimation + 1) / Float32(2task.decimation)
    p = s.p .+ task.dt .* (s.v .+ c .* dv)
    q = _sm_integrate_quat(s.q, s.w .+ c .* dw, task.dt)
    joint = s.joint .+ task.dt .* (s.jointv .+ c .* dj)
    return vcat(p, q, joint, s.v .+ dv, s.w .+ dw, s.jointv .+ dj)
end

# Half the squared Frobenius rotation error equals 4(1-dot(q1,q2)^2).
# This smooth, sign-invariant error has theta^2 small-angle behavior.
_sm_rotation_error(a, b) = 4 .* max.(0, 1 .- sum(a .* b; dims=1).^2)
function _sm_angle_error(a, b)
    relative = _sm_qmul(_sm_conj(a), b)
    sine = sqrt.(sum(abs2, relative[2:4, :]; dims=1) .+ eps(eltype(a))^2)
    return (2 .* atan.(sine, abs.(relative[1:1, :]))).^2
end
function dynamics_error(task::GenCoordTask, predicted, target)
    p, t = _sm_parts(task, predicted), _sm_parts(task, target)
    rootpos = sum(abs2, p.p .- t.p; dims=1) ./ 0.01f0^2
    rootrot = _sm_rotation_error(p.q, t.q) ./ 0.02f0^2
    joint = sum(abs2, p.joint .- t.joint; dims=1) ./ 0.1f0^2
    velocity = sum(abs2, p.jointv .- t.jointv; dims=1) ./ 3.14f0^2
    # Official loss treats root rotation as nine matrix channels scaled sqrt(1/2).
    return sum(rootpos .+ rootrot .+ joint .+ velocity) /
           (size(predicted, 2) * (12 + 2task.joints))
end

function _sm_rot6(q)
    w, x, y, z = q[1:1, :], q[2:2, :], q[3:3, :], q[4:4, :]
    # First two rotation-matrix columns flattened in Python row-major order.
    return vcat(1 .- 2 .* (y.^2 .+ z.^2), 2 .* (x .* y .- w .* z),
                2 .* (x .* y .+ w .* z), 1 .- 2 .* (x.^2 .+ z.^2),
                2 .* (x .* z .- w .* y), 2 .* (y .* z .+ w .* x))
end

"""Build future joint/anchor goals from S×B×F references, oldest future first."""
function policy_goal(task::GenCoordTask, state, references)
    current = _sm_parts(task, state)
    frames = [_sm_parts(task, references[:, :, k]) for k in axes(references, 3)]
    content = reduce(vcat, [vcat(f.joint, f.jointv) for f in frames])
    qi = _sm_conj(current.q)
    positions = reduce(vcat, [_sm_rotate(qi, f.p .- current.p) for f in frames])
    rotations = reduce(vcat, [_sm_rot6(_sm_qmul(qi, f.q)) for f in frames])
    return (actor=vcat(content, rotations), critic=vcat(content, positions, rotations))
end

function _sm_yaw(q)
    yaw = atan.(2 .* (q[1:1, :] .* q[4:4, :] .+ q[2:2, :] .* q[3:3, :]),
                1 .- 2 .* (q[3:3, :].^2 .+ q[4:4, :].^2))
    return vcat(cos.(yaw ./ 2), zero.(yaw), zero.(yaw), sin.(yaw ./ 2))
end

function _sm_body_tracking(task, state, reference)
    s, r = _sm_parts(task, state), _sm_parts(task, reference)
    predicted = body_kinematics(task, state)
    target = body_kinematics(task, reference)
    heading = _sm_yaw(_sm_qmul(s.q, _sm_conj(r.q)))
    anchor = vcat(s.p[1:2, :], r.p[3:3, :])
    terms = map(axes(predicted.position, 3)) do body
        position = anchor .+ _sm_rotate(heading, target.position[:, :, body] .- r.p)
        orientation = _sm_qmul(heading, target.quaternion[:, :, body])
        velocity = _sm_rotate(heading, target.linear_velocity[:, :, body])
        angular = _sm_rotate(heading, target.angular_velocity[:, :, body])
        (sum(abs2, predicted.position[:, :, body] .- position; dims=1),
         _sm_angle_error(predicted.quaternion[:, :, body], orientation),
         sum(abs2, predicted.linear_velocity[:, :, body] .- velocity; dims=1),
         sum(abs2, predicted.angular_velocity[:, :, body] .- angular; dims=1))
    end
    errors = ntuple(i -> reduce(+, [t[i] for t in terms]) ./ length(terms), 4)
    rootpos = sum(abs2, s.p .- r.p; dims=1)
    rootrot = _sm_angle_error(s.q, r.q)
    return 0.5f0 .* exp.(.-rootpos ./ 0.3f0^2) .+
           0.5f0 .* exp.(.-rootrot ./ 0.4f0^2) .+
           exp.(.-errors[1] ./ 0.3f0^2) .+ exp.(.-errors[2] ./ 0.4f0^2) .+
           exp.(.-errors[3]) .+ exp.(.-errors[4] ./ 3.14f0^2)
end

"""SuperMimic six-term body reward when a skeleton is supplied.

Without a skeleton, joint position/velocity kernels replace body pose kernels.
The action-rate and joint-limit penalties and smooth height/tilt termination
apply to both variants. Rewards are scaled by the control timestep.
"""
function tracking_reward(task::GenCoordTask, next_state, reference, action, previous_action)
    s, r = _sm_parts(task, next_state), _sm_parts(task, reference)
    rootpos = sum(abs2, s.p .- r.p; dims=1)
    rootrot = _sm_rotation_error(s.q, r.q)
    jointpos = sum(abs2, s.joint .- r.joint; dims=1) ./ task.joints
    jointvel = sum(abs2, s.jointv .- r.jointv; dims=1) ./ task.joints
    linvel = sum(abs2, s.v .- r.v; dims=1)
    angvel = sum(abs2, s.w .- r.w; dims=1)
    joint_reward = 0.5f0 .* exp.(.-rootpos ./ 0.3f0^2) .+
               0.5f0 .* exp.(.-rootrot ./ 0.4f0^2) .+
               exp.(.-jointpos ./ 0.3f0^2) .+ exp.(.-jointvel ./ 3.14f0^2) .+
               exp.(.-linvel) .+ exp.(.-angvel ./ 3.14f0^2)
    positive = task.skeleton === nothing ? joint_reward : _sm_body_tracking(task, next_state, reference)
    rate = sum(abs2, action .- previous_action; dims=1)
    limit = sum(max.(task.joint_lower .- s.joint, 0) .+
                max.(s.joint .- task.joint_upper, 0); dims=1)
    reward = task.dt .* (positive .- 0.1f0 .* rate .- 2f0 .* limit)
    height = abs.(s.p[3:3, :] .- r.p[3:3, :]) ./ task.height_threshold
    tilt = abs.(_sm_gravity(s.q)[3:3, :] .- _sm_gravity(r.q)[3:3, :]) ./
           task.orientation_threshold
    normalized = (max.(height, tilt) .- 1) ./ task.termination_softness
    termination = 1 ./ (1 .+ exp.(.-normalized))
    return reward, termination
end
