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
    coordinates, batch, bodies = size(array)
    return reshape(permutedims(array, (1, 3, 2)), coordinates * bodies, batch)
end

function model_state(task::MaxCoordTask, state)
    b = body_kinematics(task.generalized, state)
    return vcat(_sm_stack_bodies(b.position), _sm_stack_bodies(b.quaternion),
                _sm_stack_bodies(b.linear_velocity), _sm_stack_bodies(b.angular_velocity))
end

# Keep coordinate, body and batch axes separate so each quaternion operation
# processes the whole skeleton in one array broadcast.
function _sm_max_tensor_parts(task, state)
    b, batch = task.bodies, size(state, 2)
    quaternion = _sm_unitquat(reshape(view(state, 3b+1:7b, :), 4, b * batch))
    return (position=reshape(view(state, 1:3b, :), 3, b, batch),
            quaternion=reshape(quaternion, 4, b, batch),
            velocity=reshape(view(state, 7b+1:10b, :), 3, b, batch),
            angular=reshape(view(state, 10b+1:13b, :), 3, b, batch))
end

_sm_max_root(x) = view(x, :, 1:1, :)
_sm_max_flat(x) = reshape(x, size(x, 1) * size(x, 2), size(x, 3))

function _sm_max_local_tensors(task, state)
    world = _sm_max_tensor_parts(task, state)
    rootq = _sm_max_root(world.quaternion)
    inverse = _sm_conj(rootq)
    return (position=_sm_rotate(inverse, world.position .- _sm_max_root(world.position)),
            quaternion=_sm_qmul(inverse, world.quaternion),
            velocity=_sm_rotate(inverse, world.velocity),
            angular=_sm_rotate(inverse, world.angular), world=world)
end

function state_features(task::MaxCoordTask, state)
    s = _sm_max_local_tensors(task, state)
    rootp = reshape(_sm_max_root(s.world.position), 3, :)
    rootq = reshape(_sm_max_root(s.world.quaternion), 4, :)
    return vcat(_sm_max_flat(s.position), _sm_max_flat(_sm_rot6(s.quaternion)),
                _sm_max_flat(s.velocity), _sm_max_flat(s.angular),
                view(rootp, 3:3, :), _sm_gravity(rootq))
end

function integrate_state(task::MaxCoordTask, state, delta)
    s = _sm_max_tensor_parts(task, state)
    bodies, batch = task.bodies, size(state, 2)
    c = Float32(task.decimation + 1) / Float32(2task.decimation)
    rootq = _sm_max_root(s.quaternion)
    dv = _sm_rotate(rootq, reshape(view(delta, 1:3bodies, :), 3, bodies, batch))
    dw = _sm_rotate(rootq, reshape(view(delta, 3bodies+1:6bodies, :), 3, bodies, batch))
    position = _sm_advance_position(s.position, s.velocity, dv, task.dt, c)
    quaternion = _sm_integrate_quat(s.quaternion, _sm_pose_velocity(s.angular, dw, c), task.dt)
    return vcat(_sm_max_flat(position), _sm_max_flat(quaternion),
                _sm_max_flat(s.velocity .+ dv), _sm_max_flat(s.angular .+ dw))
end

"""Analytic hinge positions/velocities from relative body rotations/twists."""
function generalized_state(task::MaxCoordTask, state)
    s = _sm_max_tensor_parts(task, state)
    tree = task.generalized.skeleton
    bodies = tree.joint_bodies
    parents = tree.parents[bodies]
    rest = reshape(tree.body_quaternions[:, bodies], 4, task.joints, 1)
    axes = reshape(tree.joint_axes, 3, task.joints, 1)
    parent_rotation = _sm_qmul(view(s.quaternion, :, parents, :), rest)
    relative = _sm_qmul(_sm_conj(parent_rotation), view(s.quaternion, :, bodies, :))
    signq = ifelse.(view(relative, 1:1, :, :) .< 0, -1f0, 1f0)
    sine = sum(view(relative, 2:4, :, :) .* axes; dims=1) .* signq
    cosine = view(relative, 1:1, :, :) .* signq
    position = 2 .* atan.(sine, cosine)
    axisworld = _sm_rotate(parent_rotation, axes)
    relative_angular = view(s.angular, :, bodies, :) .- view(s.angular, :, parents, :)
    velocity = sum(relative_angular .* axisworld; dims=1)
    return vcat(reshape(_sm_max_root(s.position), 3, :),
                reshape(_sm_max_root(s.quaternion), 4, :),
                reshape(position, task.joints, :),
                reshape(_sm_max_root(s.velocity), 3, :),
                reshape(_sm_max_root(s.angular), 3, :),
                reshape(velocity, task.joints, :))
end

function dynamics_error(task::MaxCoordTask, predicted, target)
    p, t = _sm_max_local_tensors(task, predicted), _sm_max_local_tensors(task, target)
    pr, tr = _sm_max_root(p.world.quaternion), _sm_max_root(t.world.quaternion)
    rootpos = sum(abs2, _sm_max_root(p.world.position) .- _sm_max_root(t.world.position); dims=1) ./ 0.01f0^2
    rootrot = 4 .* max.(0, 1 .- sum(pr .* tr; dims=1).^2) ./ 0.02f0^2
    bodypos = sum(abs2, view(p.position, :, 2:task.bodies, :) .- view(t.position, :, 2:task.bodies, :); dims=1) ./ 0.05f0^2
    bodyrot = sum(abs2, _sm_rot6(view(p.quaternion, :, 2:task.bodies, :)) .-
                       _sm_rot6(view(t.quaternion, :, 2:task.bodies, :)); dims=1) ./ 0.1f0^2
    bodyvel = sum(abs2, view(p.velocity, :, 2:task.bodies, :) .- view(t.velocity, :, 2:task.bodies, :); dims=1)
    bodyavel = sum(abs2, view(p.angular, :, 2:task.bodies, :) .- view(t.angular, :, 2:task.bodies, :); dims=1) ./ 3.14f0^2
    # A single device reduction also avoids one host synchronization per body.
    terms = cat(rootpos .+ rootrot, bodypos .+ bodyrot .+ bodyvel .+ bodyavel; dims=2)
    return sum(terms) / (size(predicted, 2) * (12 + 15(task.bodies - 1)))
end

# State features already contain the local body coordinates, in position,
# rot6, linear velocity and angular velocity blocks. Score their non-root
# channels directly during the rollout that fed these features to the MLP.
@views function _maxcoord_feature_error(task, predicted, target, p_features, t_features)
    b = task.bodies
    rootpos = sum(abs2, predicted[1:3, :] .- target[1:3, :]; dims=1) ./ 0.01f0^2
    p_root = _sm_unitquat(predicted[3b+1:3b+4, :])
    t_root = _sm_unitquat(target[3b+1:3b+4, :])
    rootrot = _sm_rotation_error(p_root, t_root) ./ 0.02f0^2
    pos = 4:3b
    rot = 3b+7:9b
    vel = 9b+4:12b
    angular = 12b+4:15b
    bodypos = sum(abs2, p_features[pos, :] .- t_features[pos, :]; dims=1) ./ 0.05f0^2
    bodyrot = sum(abs2, p_features[rot, :] .- t_features[rot, :]; dims=1) ./ 0.1f0^2
    bodyvel = sum(abs2, p_features[vel, :] .- t_features[vel, :]; dims=1)
    bodyavel = sum(abs2, p_features[angular, :] .- t_features[angular, :]; dims=1) ./ 3.14f0^2
    return sum(rootpos .+ rootrot .+ bodypos .+ bodyrot .+ bodyvel .+ bodyavel) /
        (size(predicted, 2) * (12 + 15(b - 1)))
end

function policy_goal(task::MaxCoordTask, state, references)
    # Reference clips retain measured generalized coordinates. Only the current
    # root pose is needed to express their anchor window, avoiding needless IK
    # in the policy input's differentiable path.
    bodies = task.bodies
    root_position = view(state, 1:3, :)
    root_quaternion = _sm_unitquat(view(state, 3bodies+1:3bodies+4, :))
    return _sm_goal_from_root(task.generalized, root_position, root_quaternion, references)
end

function actor_goal(task::MaxCoordTask, state, references)
    bodies = task.bodies
    root_position = view(state, 1:3, :)
    root_quaternion = _sm_unitquat(view(state, 3bodies+1:3bodies+4, :))
    return _sm_goal_from_root(task.generalized, root_position, root_quaternion, references, Val(false))
end

function tracking_reward(task::MaxCoordTask, next_state, reference, action, previous_action)
    s, r = _sm_max_tensor_parts(task, next_state), _sm_max_tensor_parts(task, reference)
    batch = size(next_state, 2)
    root_position = reshape(_sm_max_root(s.position), 3, batch)
    root_quaternion = reshape(_sm_max_root(s.quaternion), 4, batch)
    target_position = reshape(_sm_max_root(r.position), 3, batch)
    target_quaternion = reshape(_sm_max_root(r.quaternion), 4, batch)
    heading = _sm_yaw(_sm_qmul(root_quaternion, _sm_conj(target_quaternion)))
    anchor = vcat(view(root_position, 1:2, :), view(target_position, 3:3, :))
    heading_tensor = reshape(heading, 4, 1, batch)
    tracked = task.tracked_bodies
    predicted_position = view(s.position, :, tracked, :)
    predicted_quaternion = view(s.quaternion, :, tracked, :)
    predicted_velocity = view(s.velocity, :, tracked, :)
    predicted_angular = view(s.angular, :, tracked, :)
    target_position_tensor = reshape(anchor, 3, 1, batch) .+
        _sm_rotate(heading_tensor, view(r.position, :, tracked, :) .- _sm_max_root(r.position))
    target_quaternion_tensor = _sm_qmul(heading_tensor, view(r.quaternion, :, tracked, :))
    target_velocity = _sm_rotate(heading_tensor, view(r.velocity, :, tracked, :))
    target_angular = _sm_rotate(heading_tensor, view(r.angular, :, tracked, :))
    relative_rotation = _sm_qmul(_sm_conj(predicted_quaternion), target_quaternion_tensor)
    sine = sqrt.(sum(abs2, view(relative_rotation, 2:4, :, :); dims=1) .+ eps(eltype(next_state))^2)
    rotation_error = (2 .* atan.(sine, abs.(view(relative_rotation, 1:1, :, :)))).^2
    position_error = sum(abs2, predicted_position .- target_position_tensor; dims=1)
    velocity_error = sum(abs2, predicted_velocity .- target_velocity; dims=1)
    angular_error = sum(abs2, predicted_angular .- target_angular; dims=1)
    average_error(x) = reshape(sum(x; dims=2), 1, batch) ./ length(tracked)
    rootpos = sum(abs2, root_position .- target_position; dims=1)
    rootrot = _sm_angle_error(root_quaternion, target_quaternion)
    positive = 0.5f0 .* exp.(.-rootpos ./ 0.3f0^2) .+
               0.5f0 .* exp.(.-rootrot ./ 0.4f0^2) .+
               exp.(.-average_error(position_error) ./ 0.3f0^2) .+
               exp.(.-average_error(rotation_error) ./ 0.4f0^2) .+
               exp.(.-average_error(velocity_error)) .+
               exp.(.-average_error(angular_error) ./ 3.14f0^2)
    joint = view(generalized_state(task, next_state), 8:7+task.joints, :)
    g = task.generalized
    limits = sum(max.(g.joint_lower .- joint, 0) .+ max.(joint .- g.joint_upper, 0); dims=1)
    rate = sum(abs2, action .- previous_action; dims=1)
    reward = task.dt .* (positive .- 0.1f0 .* rate .- 2f0 .* limits)
    height = abs.(view(root_position, 3:3, :) .- view(target_position, 3:3, :)) ./ g.height_threshold
    tilt = abs.(view(_sm_gravity(root_quaternion), 3:3, :) .-
                view(_sm_gravity(target_quaternion), 3:3, :)) ./ g.orientation_threshold
    termination = 1 ./ (1 .+ exp.(.-(max.(height, tilt) .- 1) ./ g.termination_softness))
    return reward, termination
end
