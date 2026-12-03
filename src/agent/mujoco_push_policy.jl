# Plan in normalized joint coordinates shared by the gantry and overhead
# camera. The passive puck is a disk expanded by the pusher's radius.
_push_distance(a, b) = hypot(a[1] - b[1], a[2] - b[2])

function _push_segment_clearance(start, finish, puck)
    dx, dy = finish .- start
    px, py = puck .- start
    length_squared = dx^2 + dy^2
    length_squared == 0 && return hypot(px, py)
    fraction = clamp((px * dx + py * dy) / length_squared, 0.0, 1.0)
    return hypot(px - fraction * dx, py - fraction * dy)
end

function _push_plan(phase, target)
    joint1, joint2 = map(_mujoco_normalized_control, target)
    return (; phase, joint1, joint2)
end

function _mujoco_push_target(
    robot::Tuple{Real,Real}, puck::Tuple{Real,Real}, goal::Tuple{Real,Real}; contact_radius,
)
    robot, puck, goal = map(position -> map(_mujoco_normalized_control, position), (robot, puck, goal))
    radius = _safety_positive_float64(contact_radius, "contact_radius")
    radius < 1 || throw(ArgumentError("contact radius is too large for the workspace"))
    goal_distance = _push_distance(goal, puck)
    goal_distance > 1e-6 || throw(ArgumentError("puck and goal must have distinct positions"))
    direction = (goal .- puck) ./ goal_distance
    offset = puck .- robot
    along = offset[1] * direction[1] + offset[2] * direction[2]
    lateral = abs(offset[1] * direction[2] - offset[2] * direction[1])
    if radius - 0.02 <= along <= radius + 0.21 && lateral <= 0.055
        # The small overrun leaves room for servo lag and contact compliance.
        return _push_plan(:push, goal .- max(0.0, radius - 0.05) .* direction)
    end

    # Place the pusher 27 mm behind the contact point for 200 mm joint travel.
    approach = _push_plan(:approach, puck .- (radius + 0.135) .* direction)
    destination = (approach.joint1, approach.joint2)
    clearance = radius + 0.015
    _push_segment_clearance(robot, destination, puck) >= clearance && return approach

    current_radius = _push_distance(robot, puck)
    if radius - 0.02 <= current_radius < clearance
        # Move directly away from any existing contact before rounding the puck.
        outward = (robot .- puck) ./ current_radius
        return _push_plan(:retreat, puck .+ (radius + 0.135) .* outward)
    end

    current_distance = _push_distance(robot, destination)
    best = nothing
    best_cost = Inf
    # Search waypoints on an expanded circle. Each returned segment stays clear
    # of the puck and brings the pusher closer to the approach waypoint.
    waypoint_radius = sqrt(2.0) * clearance
    for heading in 0:45:315
        waypoint = puck .+ waypoint_radius .* (cosd(heading), sind(heading))
        all(coordinate -> -1 <= coordinate <= 1, waypoint) || continue
        remaining = _push_distance(waypoint, destination)
        remaining < current_distance || continue
        _push_segment_clearance(robot, waypoint, puck) >= clearance || continue
        cost = _push_distance(robot, waypoint) + remaining
        if cost < best_cost
            best = waypoint
            best_cost = cost
        end
    end
    best === nothing && throw(ArgumentError("no clear approach to the puck within the workspace"))
    return _push_plan(:detour, best)
end

_mujoco_push_response(plan) = _mujoco_joint_targets_tool_call((; plan.joint1, plan.joint2))
