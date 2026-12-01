# Maximal-coordinate representation and velocity-delta integration adapted from
# HybridRobotics/supermimic (Apache-2.0), revision
# 5fb92297ab4fe3d86629d9f0c635334791bb0d5f, representations.py/maxcoord_helpers.py.

"""Per-body world model with analytic single-hinge joint reconstruction.

The measured simulator state remains generalized coordinates. `model_state`
converts it to [body positions; body quaternions; body velocities; body angular
velocities], retaining every body of the floating-base skeleton.
"""
struct MaxCoordTask
    generalized::GenCoordTask
    joints::Int
    bodies::Int
    dt::Float32
    decimation::Int
    tracked_bodies::Vector{Int}
end

function MaxCoordTask(task::GenCoordTask)
    tree = task.skeleton
    tree === nothing && throw(ArgumentError("maximal coordinates require a skeleton"))
    all_bodies = collect(eachindex(tree.parents))
    full_tree = DifferentiableSkeleton(; parents=tree.parents,
        body_positions=tree.body_positions, body_quaternions=tree.body_quaternions,
        joint_bodies=tree.joint_bodies, joint_positions=tree.joint_positions,
        joint_axes=tree.joint_axes, tracked_bodies=all_bodies)
    generalized = GenCoordTask(task.joints; dt=task.dt, decimation=task.decimation,
        action_scale=task.action_scale, neutral_position=task.neutral_position,
        joint_lower=task.joint_lower, joint_upper=task.joint_upper,
        height_threshold=task.height_threshold, orientation_threshold=task.orientation_threshold,
        termination_softness=task.termination_softness, skeleton=full_tree)
    return MaxCoordTask(generalized, task.joints, length(all_bodies), task.dt,
                        task.decimation, tree.tracked_bodies)
end

state_dim(task::MaxCoordTask) = 13task.bodies
action_dim(task::MaxCoordTask) = task.joints
delta_dim(task::MaxCoordTask) = 6task.bodies
max_step_reward(task::MaxCoordTask) = 5f0 * task.dt
processed_action(task::MaxCoordTask, action) = processed_action(task.generalized, action)
generalized_task(task::MaxCoordTask) = task.generalized
representation_name(::MaxCoordTask) = :maxcoord

function _sm_stack_bodies(array)
    return reduce(vcat, [array[:, :, i] for i in axes(array, 3)])
end

function model_state(task::MaxCoordTask, state)
    b = body_kinematics(task.generalized, state)
    return vcat(_sm_stack_bodies(b.position), _sm_stack_bodies(b.quaternion),
                _sm_stack_bodies(b.linear_velocity), _sm_stack_bodies(b.angular_velocity))
end

function _sm_max_parts(task, state)
    b = task.bodies
    return (position=Tuple(state[3i-2:3i, :] for i in 1:b),
            quaternion=Tuple(_sm_unitquat(state[3b+4i-3:3b+4i, :]) for i in 1:b),
            velocity=Tuple(state[7b+3i-2:7b+3i, :] for i in 1:b),
            angular=Tuple(state[10b+3i-2:10b+3i, :] for i in 1:b))
end

function _sm_local_bodies(task, state)
    s = _sm_max_parts(task, state)
    qi = _sm_conj(s.quaternion[1])
    return (position=map(p -> _sm_rotate(qi, p .- s.position[1]), s.position),
            quaternion=map(q -> _sm_qmul(qi, q), s.quaternion),
            velocity=map(v -> _sm_rotate(qi, v), s.velocity),
            angular=map(w -> _sm_rotate(qi, w), s.angular),
            height=s.position[1][3:3, :], gravity=_sm_gravity(s.quaternion[1]))
end

function state_features(task::MaxCoordTask, state)
    s = _sm_local_bodies(task, state)
    return vcat(s.position..., map(_sm_rot6, s.quaternion)...,
                s.velocity..., s.angular..., s.height, s.gravity)
end

function integrate_state(task::MaxCoordTask, state, delta)
    s = _sm_max_parts(task, state)
    c = Float32(task.decimation + 1) / Float32(2task.decimation)
    rootq = s.quaternion[1]
    changes = map(1:task.bodies) do body
        dv = _sm_rotate(rootq, delta[3body-2:3body, :])
        dw = _sm_rotate(rootq, delta[3task.bodies+3body-2:3task.bodies+3body, :])
        (p=s.position[body] .+ task.dt .* (s.velocity[body] .+ c .* dv),
         q=_sm_integrate_quat(s.quaternion[body], s.angular[body] .+ c .* dw, task.dt),
         v=s.velocity[body] .+ dv, w=s.angular[body] .+ dw)
    end
    return vcat([x.p for x in changes]..., [x.q for x in changes]...,
                [x.v for x in changes]..., [x.w for x in changes]...)
end

"""Analytic hinge positions/velocities from relative body rotations/twists."""
function generalized_state(task::MaxCoordTask, state)
    s = _sm_max_parts(task, state)
    tree = task.generalized.skeleton
    joints = map(1:task.joints) do joint
        body = tree.joint_bodies[joint]
        parent = tree.parents[body]
        rest = tree.body_quaternions[:, body:body] .+ zero.(s.quaternion[1])
        parentq = s.quaternion[parent]
        relative = _sm_qmul(_sm_conj(_sm_qmul(parentq, rest)), s.quaternion[body])
        # q and -q encode the same rotation. The principal branch is suitable
        # for G1 hinge ranges, all of which lie inside [-pi, pi].
        signq = ifelse.(relative[1:1, :] .< 0, -1f0, 1f0)
        axis = tree.joint_axes[:, joint:joint]
        sine = sum(relative[2:4, :] .* axis; dims=1) .* signq
        cosine = relative[1:1, :] .* signq
        position = 2 .* atan.(sine, cosine)
        axisworld = _sm_rotate(_sm_qmul(parentq, rest), axis .+ zero.(s.position[1]))
        velocity = sum((s.angular[body] .- s.angular[parent]) .* axisworld; dims=1)
        (position=position, velocity=velocity)
    end
    return vcat(s.position[1], s.quaternion[1], [j.position for j in joints]...,
                s.velocity[1], s.angular[1], [j.velocity for j in joints]...)
end

function dynamics_error(task::MaxCoordTask, predicted, target)
    p, t = _sm_local_bodies(task, predicted), _sm_local_bodies(task, target)
    pw, tw = _sm_max_parts(task, predicted), _sm_max_parts(task, target)
    rootpos = sum(abs2, pw.position[1] .- tw.position[1]) / 0.01f0^2
    rootrot = sum(_sm_rotation_error(pw.quaternion[1], tw.quaternion[1])) / 0.02f0^2
    error = sum(map(2:task.bodies) do body
        sum(abs2, p.position[body] .- t.position[body]) / 0.05f0^2 +
        sum(abs2, _sm_rot6(p.quaternion[body]) .- _sm_rot6(t.quaternion[body])) / 0.1f0^2 +
        sum(abs2, p.velocity[body] .- t.velocity[body]) +
        sum(abs2, p.angular[body] .- t.angular[body]) / 3.14f0^2
    end)
    return (rootpos + rootrot + error) /
           (size(predicted, 2) * (12 + 15(task.bodies - 1)))
end

function policy_goal(task::MaxCoordTask, state, references)
    # Reference clips retain measured generalized coordinates. Only the current
    # root pose is needed to express their anchor window, avoiding needless IK
    # in the policy input's differentiable path.
    current = _sm_max_parts(task, state)
    filler = zero.(references[8:end, :, 1])
    generalized = vcat(current.position[1], current.quaternion[1], filler)
    return policy_goal(task.generalized, generalized, references)
end

function tracking_reward(task::MaxCoordTask, next_state, reference, action, previous_action)
    s, r = _sm_max_parts(task, next_state), _sm_max_parts(task, reference)
    heading = _sm_yaw(_sm_qmul(s.quaternion[1], _sm_conj(r.quaternion[1])))
    anchor = vcat(s.position[1][1:2, :], r.position[1][3:3, :])
    terms = map(task.tracked_bodies) do body
        position = anchor .+ _sm_rotate(heading, r.position[body] .- r.position[1])
        quaternion = _sm_qmul(heading, r.quaternion[body])
        velocity = _sm_rotate(heading, r.velocity[body])
        angular = _sm_rotate(heading, r.angular[body])
        (sum(abs2, s.position[body] .- position; dims=1),
         _sm_angle_error(s.quaternion[body], quaternion),
         sum(abs2, s.velocity[body] .- velocity; dims=1),
         sum(abs2, s.angular[body] .- angular; dims=1))
    end
    errors = ntuple(i -> reduce(+, [t[i] for t in terms]) ./ length(terms), 4)
    rootpos = sum(abs2, s.position[1] .- r.position[1]; dims=1)
    rootrot = _sm_angle_error(s.quaternion[1], r.quaternion[1])
    positive = 0.5f0 .* exp.(.-rootpos ./ 0.3f0^2) .+
               0.5f0 .* exp.(.-rootrot ./ 0.4f0^2) .+
               exp.(.-errors[1] ./ 0.3f0^2) .+ exp.(.-errors[2] ./ 0.4f0^2) .+
               exp.(.-errors[3]) .+ exp.(.-errors[4] ./ 3.14f0^2)
    joint = _sm_parts(task.generalized, generalized_state(task, next_state)).joint
    g = task.generalized
    limits = sum(max.(g.joint_lower .- joint, 0) .+ max.(joint .- g.joint_upper, 0); dims=1)
    rate = sum(abs2, action .- previous_action; dims=1)
    reward = task.dt .* (positive .- 0.1f0 .* rate .- 2f0 .* limits)
    height = abs.(s.position[1][3:3, :] .- r.position[1][3:3, :]) ./ g.height_threshold
    tilt = abs.(_sm_gravity(s.quaternion[1])[3:3, :] .-
                _sm_gravity(r.quaternion[1])[3:3, :]) ./ g.orientation_threshold
    termination = 1 ./ (1 .+ exp.(.-(max.(height, tilt) .- 1) ./ g.termination_softness))
    return reward, termination
end
