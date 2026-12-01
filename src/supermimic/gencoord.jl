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

# Broadcast over the coordinate axis so each quaternion primitive emits one
# elementwise operation for matrices and coordinate×body×batch tensors alike.
_sm_component(a, i) = selectdim(a, 1, i:i)
_sm_component_axis(a, width) = reshape(Base.OneTo(width), width, ntuple(_ -> 1, ndims(a) - 1)...)

# Threshold comparisons preserve the component choice under ForwardDiff Dual inputs.
@inline function _sm_cross_component(i, ax, ay, az, bx, by, bz)
    x = ay * bz - az * by
    y = az * bx - ax * bz
    z = ax * by - ay * bx
    return ifelse(i < 2, x, ifelse(i < 3, y, z))
end
@views function _sm_cross(a, b)
    return _sm_cross_component.(_sm_component_axis(a, 3),
        _sm_component(a, 1), _sm_component(a, 2), _sm_component(a, 3), _sm_component(b, 1), _sm_component(b, 2), _sm_component(b, 3))
end
@inline function _sm_qmul_component(i, aw, ax, ay, az, bw, bx, by, bz)
    w = aw * bw - (ax * bx + ay * by + az * bz)
    x = aw * bx + bw * ax + (ay * bz - az * by)
    y = aw * by + bw * ay + (az * bx - ax * bz)
    z = aw * bz + bw * az + (ax * by - ay * bx)
    return ifelse(i < 2, w, ifelse(i < 3, x, ifelse(i < 4, y, z)))
end
@views function _sm_qmul(a, b)
    return _sm_qmul_component.(_sm_component_axis(a, 4),
        _sm_component(a, 1), _sm_component(a, 2), _sm_component(a, 3), _sm_component(a, 4),
        _sm_component(b, 1), _sm_component(b, 2), _sm_component(b, 3), _sm_component(b, 4))
end
@inline function _sm_rotate_component(i, qw, qx, qy, qz, vx, vy, vz)
    tx = 2 * (qy * vz - qz * vy)
    ty = 2 * (qz * vx - qx * vz)
    tz = 2 * (qx * vy - qy * vx)
    x = vx + qw * tx + (qy * tz - qz * ty)
    y = vy + qw * ty + (qz * tx - qx * tz)
    z = vz + qw * tz + (qx * ty - qy * tx)
    return ifelse(i < 2, x, ifelse(i < 3, y, z))
end
@views function _sm_rotate(q, v)
    return _sm_rotate_component.(_sm_component_axis(v, 3),
        _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4),
        _sm_component(v, 1), _sm_component(v, 2), _sm_component(v, 3))
end

_sm_unitquat(q) = q ./ sqrt.(sum(abs2, q; dims=1) .+ eps(eltype(q))^2)

@views function _sm_integrate_quat(q, omega, dt)
    half = omega .* (dt / 2)
    return _sm_unitquat(_sm_qmul(_sm_expquat(half), q))
end
@views function _sm_parts(task, state)
    n = task.joints
    return (p=state[1:3, :], q=_sm_unitquat(state[4:7, :]),
            joint=state[8:7+n, :], v=state[8+n:10+n, :],
            w=state[11+n:13+n, :], jointv=state[14+n:13+2n, :])
end

"""Differentiable body positions and spatial velocities from full root/joint state."""
@views function body_kinematics(task::GenCoordTask, state)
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

@views function state_features(task::GenCoordTask, state)
    s = _sm_parts(task, state)
    qi = _sm_conj(s.q)
    return vcat(s.p[3:3, :], _sm_gravity(s.q), _sm_rotate(qi, s.v),
                _sm_rotate(qi, s.w), s.joint, s.jointv)
end

processed_action(task::GenCoordTask, action) =
    action .* task.action_scale .+ task.neutral_position

Zygote.@adjoint function processed_action(task::GenCoordTask, action)
    pullback(gradient) = (nothing, gradient .* task.action_scale)
    return processed_action(task, action), pullback
end

# The simulator timestep and substep weight are fixed. Their tangents would
# otherwise reduce arrays to host scalars on CUDA and are never used.
_sm_pose_velocity(velocity, delta, weight) = velocity .+ weight .* delta
_sm_advance_position(position, velocity, delta, dt, weight) =
    position .+ dt .* _sm_pose_velocity(velocity, delta, weight)

Zygote.@adjoint function _sm_pose_velocity(velocity, delta, weight)
    pullback(gradient) = (gradient, weight .* gradient, nothing)
    return _sm_pose_velocity(velocity, delta, weight), pullback
end

Zygote.@adjoint function _sm_advance_position(position, velocity, delta, dt, weight)
    function pullback(gradient)
        scaled = dt .* gradient
        return gradient, scaled, weight .* scaled, nothing, nothing
    end
    return _sm_advance_position(position, velocity, delta, dt, weight), pullback
end

@views function integrate_state(task::GenCoordTask, state, delta)
    s = _sm_parts(task, state)
    dv = _sm_rotate(s.q, delta[1:3, :])
    dw = _sm_rotate(s.q, delta[4:6, :])
    dj = delta[7:6+task.joints, :]
    c = Float32(task.decimation + 1) / Float32(2task.decimation)
    p = _sm_advance_position(s.p, s.v, dv, task.dt, c)
    q = _sm_integrate_quat(s.q, _sm_pose_velocity(s.w, dw, c), task.dt)
    joint = _sm_advance_position(s.joint, s.jointv, dj, task.dt, c)
    return vcat(p, q, joint, s.v .+ dv, s.w .+ dw, s.jointv .+ dj)
end

# Half the squared Frobenius rotation error equals 4(1-dot(q1,q2)^2).
# This smooth, sign-invariant error has theta^2 small-angle behavior.
_sm_rotation_error(a, b) = 4 .* max.(0, 1 .- sum(a .* b; dims=1).^2)
@views function _sm_angle_error(a, b)
    relative = _sm_qmul(_sm_conj(a), b)
    sine = sqrt.(sum(abs2, relative[2:4, :]; dims=1) .+ eps(eltype(a))^2)
    return (2 .* atan.(sine, abs.(relative[1:1, :]))).^2
end
@views function dynamics_error(task::GenCoordTask, predicted, target)
    p, t = _sm_parts(task, predicted), _sm_parts(task, target)
    rootpos = sum(abs2, p.p .- t.p; dims=1) ./ 0.01f0^2
    rootrot = _sm_rotation_error(p.q, t.q) ./ 0.02f0^2
    joint = sum(abs2, p.joint .- t.joint; dims=1) ./ 0.1f0^2
    velocity = sum(abs2, p.jointv .- t.jointv; dims=1) ./ 3.14f0^2
    # Official loss treats root rotation as nine matrix channels scaled sqrt(1/2).
    return sum(rootpos .+ rootrot .+ joint .+ velocity) /
           (size(predicted, 2) * (12 + 2task.joints))
end

@inline function _sm_rot6_component(i, w, x, y, z)
    a = 1 - 2 * (y^2 + z^2)
    b = 2 * (x * y - w * z)
    c = 2 * (x * y + w * z)
    d = 1 - 2 * (x^2 + z^2)
    e = 2 * (x * z - w * y)
    f = 2 * (y * z + w * x)
    return ifelse(i < 2, a, ifelse(i < 3, b, ifelse(i < 4, c,
        ifelse(i < 5, d, ifelse(i < 6, e, f)))))
end
@views function _sm_rot6(q)
    return _sm_rot6_component.(_sm_component_axis(q, 6),
        _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4))
end
_sm_conj_component(i, q) = ifelse(i < 2, q, -q)
_sm_conj(q) = _sm_conj_component.(_sm_component_axis(q, 4), q)
@inline function _sm_gravity_component(i, w, x, y, z)
    gx = 2 * (w * y - x * z)
    gy = -2 * (w * x + y * z)
    gz = 2 * (x^2 + y^2) - 1
    return ifelse(i < 2, gx, ifelse(i < 3, gy, gz))
end
@views function _sm_gravity(q)
    return _sm_gravity_component.(_sm_component_axis(q, 3),
        _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4))
end

# Analytic vector - Jacobian products keep coordinate derivatives in one broadcast
# per argument instead of differentiating every scalar component separately.
function _sm_unbroadcast(input, gradient)
    dims = Tuple(d for d in 1:ndims(gradient) if size(input, d) == 1 && size(gradient, d) != 1)
    reduced = isempty(dims) ? gradient : sum(gradient; dims)
    return reshape(reduced, size(input))
end

@inline function _sm_qmul_left_component(i, bw, bx, by, bz, gw, gx, gy, gz)
    w = gw * bw + gx * bx + gy * by + gz * bz
    x = -gw * bx + gx * bw - gy * bz + gz * by
    y = -gw * by + gx * bz + gy * bw - gz * bx
    z = -gw * bz - gx * by + gy * bx + gz * bw
    return ifelse(i < 2, w, ifelse(i < 3, x, ifelse(i < 4, y, z)))
end
@inline function _sm_qmul_right_component(i, aw, ax, ay, az, gw, gx, gy, gz)
    w = gw * aw + gx * ax + gy * ay + gz * az
    x = -gw * ax + gx * aw + gy * az - gz * ay
    y = -gw * ay - gx * az + gy * aw + gz * ax
    z = -gw * az + gx * ay - gy * ax + gz * aw
    return ifelse(i < 2, w, ifelse(i < 3, x, ifelse(i < 4, y, z)))
end
Zygote.@adjoint function _sm_qmul(a::AbstractArray{<:Real}, b::AbstractArray{<:Real})
    output = _sm_qmul(a, b)
    function pullback(gradient)
        ga = _sm_qmul_left_component.(_sm_component_axis(output, 4),
            _sm_component(b, 1), _sm_component(b, 2), _sm_component(b, 3), _sm_component(b, 4),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3), _sm_component(gradient, 4))
        gb = _sm_qmul_right_component.(_sm_component_axis(output, 4),
            _sm_component(a, 1), _sm_component(a, 2), _sm_component(a, 3), _sm_component(a, 4),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3), _sm_component(gradient, 4))
        return _sm_unbroadcast(a, ga), _sm_unbroadcast(b, gb)
    end
    return output, pullback
end

@inline function _sm_rotate_quat_component(i, w, x, y, z, vx, vy, vz, gx, gy, gz)
    dotuv = x * vx + y * vy + z * vz
    dotgu = gx * x + gy * y + gz * z
    dotgv = gx * vx + gy * vy + gz * vz
    gw = 2 * (gx * (y * vz - z * vy) + gy * (z * vx - x * vz) + gz * (x * vy - y * vx))
    qx = 2 * w * (vy * gz - vz * gy) + 2 * (dotuv * gx + dotgu * vx - 2 * dotgv * x)
    qy = 2 * w * (vz * gx - vx * gz) + 2 * (dotuv * gy + dotgu * vy - 2 * dotgv * y)
    qz = 2 * w * (vx * gy - vy * gx) + 2 * (dotuv * gz + dotgu * vz - 2 * dotgv * z)
    return ifelse(i < 2, gw, ifelse(i < 3, qx, ifelse(i < 4, qy, qz)))
end
@inline function _sm_rotate_vector_component(i, w, x, y, z, gx, gy, gz)
    # The transpose of the polynomial rotation is its conjugate polynomial,
    # including when the quaternion has not yet been normalized.
    return _sm_rotate_component(i, w, -x, -y, -z, gx, gy, gz)
end
Zygote.@adjoint function _sm_rotate(q::AbstractArray{<:Real}, v::AbstractArray{<:Real})
    output = _sm_rotate(q, v)
    function pullback(gradient)
        gq = _sm_rotate_quat_component.(_sm_component_axis(output, 4),
            _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4),
            _sm_component(v, 1), _sm_component(v, 2), _sm_component(v, 3),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3))
        gv = _sm_rotate_vector_component.(_sm_component_axis(output, 3),
            _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3))
        return _sm_unbroadcast(q, gq), _sm_unbroadcast(v, gv)
    end
    return output, pullback
end

Zygote.@adjoint function _sm_cross(a::AbstractArray{<:Real}, b::AbstractArray{<:Real})
    output = _sm_cross(a, b)
    return output, gradient -> (_sm_unbroadcast(a, _sm_cross(b, gradient)),
                                _sm_unbroadcast(b, _sm_cross(gradient, a)))
end
Zygote.@adjoint function _sm_conj(q::AbstractArray{<:Real})
    return _sm_conj(q), gradient -> (_sm_conj(gradient), )
end

@inline function _sm_rot6_pullback_component(i, w, x, y, z, g1, g2, g3, g4, g5, g6)
    gw = -2 * z * g2 + 2 * z * g3 - 2 * y * g5 + 2 * x * g6
    gx = 2 * y * g2 + 2 * y * g3 - 4 * x * g4 + 2 * z * g5 + 2 * w * g6
    gy = -4 * y * g1 + 2 * x * g2 + 2 * x * g3 - 2 * w * g5 + 2 * z * g6
    gz = -4 * z * g1 - 2 * w * g2 + 2 * w * g3 - 4 * z * g4 + 2 * x * g5 + 2 * y * g6
    return ifelse(i < 2, gw, ifelse(i < 3, gx, ifelse(i < 4, gy, gz)))
end
Zygote.@adjoint function _sm_rot6(q::AbstractArray{<:Real})
    output = _sm_rot6(q)
    function pullback(gradient)
        result = _sm_rot6_pullback_component.(_sm_component_axis(q, 4),
            _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3),
            _sm_component(gradient, 4), _sm_component(gradient, 5), _sm_component(gradient, 6))
        return (result,)
    end
    return output, pullback
end

@inline function _sm_gravity_pullback_component(i, w, x, y, z, gx, gy, gz)
    dw = 2 * y * gx - 2 * x * gy
    dx = -2 * z * gx - 2 * w * gy + 4 * x * gz
    dy = 2 * w * gx - 2 * z * gy + 4 * y * gz
    dz = -2 * x * gx - 2 * y * gy
    return ifelse(i < 2, dw, ifelse(i < 3, dx, ifelse(i < 4, dy, dz)))
end
Zygote.@adjoint function _sm_gravity(q::AbstractArray{<:Real})
    output = _sm_gravity(q)
    function pullback(gradient)
        result = _sm_gravity_pullback_component.(_sm_component_axis(q, 4),
            _sm_component(q, 1), _sm_component(q, 2), _sm_component(q, 3), _sm_component(q, 4),
            _sm_component(gradient, 1), _sm_component(gradient, 2), _sm_component(gradient, 3))
        return (result,)
    end
    return output, pullback
end

function _sm_expquat(half)
    radius = sqrt.(sum(abs2, half; dims=1) .+ eps(eltype(half))^2)
    return cat(cos.(radius), half .* (sin.(radius) ./ radius); dims=1)
end

@inline function _sm_expquat_radial(radius)
    square = radius * radius
    # The direct expression loses all significant digits near zero in Float32.
    return ifelse(square < oftype(square, 0.0001),
        -one(radius) / 3 + square / 30 - square^2 / 840,
        (radius * cos(radius) - sin(radius)) / radius^3)
end

Zygote.@adjoint function _sm_expquat(half::AbstractArray{<:Real})
    radius = sqrt.(sum(abs2, half; dims=1) .+ eps(eltype(half))^2)
    sinc = sin.(radius) ./ radius
    output = cat(cos.(radius), half .* sinc; dims=1)
    function pullback(gradient)
        vector_gradient = selectdim(gradient, 1, 2:4)
        scalar_gradient = selectdim(gradient, 1, 1:1)
        radial_gradient = sum(vector_gradient .* half; dims=1) .* _sm_expquat_radial.(radius) .-
            scalar_gradient .* sinc
        return (vector_gradient .* sinc .+ half .* radial_gradient, )
    end
    return output, pullback
end

Zygote.@adjoint function _sm_integrate_quat(q::AbstractArray{<:Real}, omega::AbstractArray{<:Real}, dt::Real)
    half = omega .* (dt / 2)
    dq, exponential_back = Zygote.pullback(_sm_expquat, half)
    raw, product_back = Zygote.pullback(_sm_qmul, dq, q)
    output, normalization_back = Zygote.pullback(_sm_unitquat, raw)
    function pullback(gradient)
        raw_gradient = only(normalization_back(gradient))
        exponential_gradient, q_gradient = product_back(raw_gradient)
        omega_gradient = only(exponential_back(exponential_gradient)) .* (dt / 2)
        # dt is an immutable control-rate setting in both representations.
        return q_gradient, omega_gradient, nothing
    end
    return output, pullback
end

Zygote.@adjoint function _sm_unitquat(q::AbstractArray{<:Real})
    radius = sqrt.(sum(abs2, q; dims=1) .+ eps(eltype(q))^2)
    output = q ./ radius
    function pullback(gradient)
        projection = sum(output .* gradient; dims=1)
        return ((gradient .- output .* projection) ./ radius, )
    end
    return output, pullback
end

"""Build future joint/anchor goals from S×B×F references, oldest future first."""
@views function policy_goal(task::GenCoordTask, state, references)
    current = _sm_parts(task, state)
    return _sm_goal_from_root(task, current.p, current.q, references)
end

@views function actor_goal(task::GenCoordTask, state, references)
    current = _sm_parts(task, state)
    return _sm_goal_from_root(task, current.p, current.q, references, Val(false))
end

@views function _sm_goal_from_root(task, root_position, root_quaternion, references,
                                  ::Val{with_critic}=Val(true)) where {with_critic}
    batch, frames = size(references, 2), size(references, 3)
    # Build every future frame together. Keeping batch as the middle axis
    # preserves the per-sample frame ordering when the feature blocks flatten.
    future = _sm_parts(task, reshape(references, size(references, 1), :))
    joints = reshape(vcat(future.joint, future.jointv), 2task.joints, batch, frames)
    content = reshape(permutedims(joints, (1, 3, 2)), 2task.joints * frames, batch)
    inverse = reshape(_sm_conj(root_quaternion), 4, batch, 1)
    targetq = reshape(future.q, 4, batch, frames)
    rotations = _sm_rot6(_sm_qmul(inverse, targetq))
    rotation_goal = reshape(permutedims(rotations, (1, 3, 2)), 6frames, batch)
    actor = vcat(content, rotation_goal)
    if with_critic
        relative = reshape(future.p, 3, batch, frames) .- reshape(root_position, 3, batch, 1)
        positions = _sm_rotate(inverse, relative)
        position_goal = reshape(permutedims(positions, (1, 3, 2)), 3frames, batch)
        return (actor=actor, critic=vcat(content, position_goal, rotation_goal))
    end
    return actor
end

@views function _sm_yaw(q)
    yaw = atan.(2 .* (q[1:1, :] .* q[4:4, :] .+ q[2:2, :] .* q[3:3, :]),
                1 .- 2 .* (q[3:3, :].^2 .+ q[4:4, :].^2))
    return vcat(cos.(yaw ./ 2), zero.(yaw), zero.(yaw), sin.(yaw ./ 2))
end

@views function _sm_body_tracking(task, state, reference)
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
@views function tracking_reward(task::GenCoordTask, next_state, reference, action, previous_action)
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
