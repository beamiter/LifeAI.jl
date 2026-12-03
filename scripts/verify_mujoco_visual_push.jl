#!/usr/bin/env julia

include("verify_mujoco_visual_vla.jl")

const PUSH_CAMERA_TASKS = ("push01", "push02", "push03")
const PUSH_CONTACT_RADIUS = (0.042 + 0.046) / JOINT_TRAVEL_METRES
const PUSH_GOAL_RADIUS_METRES = 0.040

function push_marker_mask(marker::Symbol)
    marker === :robot && return (red, green, blue) -> red <= 110 && green >= 150 && blue >= 145
    marker === :puck && return (red, green, blue) -> red >= 160 && green <= 105 && blue >= 140
    marker === :goal && return (red, green, blue) -> red >= 180 && green >= 140 && blue <= 115
    throw(ArgumentError("Unknown MuJoCo push marker: $marker"))
end

function push_marker_roi(height, width, bbox)
    bbox === nothing && return (1:height, 1:width)
    bbox isa NTuple{4,Int} || throw(ArgumentError("Expected an integer normalized bbox"))
    x1, y1, x2, y2 = bbox
    0 <= x1 < x2 <= 1000 && 0 <= y1 < y2 <= 1000 ||
        throw(ArgumentError("Normalized bbox corners must be ordered within [0, 1000]"))
    rows = max(1, ceil(Int, y1 * height / 1000 + 0.5)):min(height, floor(Int, y2 * height / 1000 + 0.5))
    cols = max(1, ceil(Int, x1 * width / 1000 + 0.5)):min(width, floor(Int, x2 * width / 1000 + 0.5))
    return (rows, cols)
end

function push_marker_joint(frame::AbstractArray{UInt8,3}, marker::Symbol; bbox=nothing)
    height, width, channels = size(frame)
    channels == 3 && height > 0 && width > 0 || throw(ArgumentError("Expected a nonempty RGB image"))
    matches = push_marker_mask(marker)
    rows, columns = push_marker_roi(height, width, bbox)
    pixels = 0
    row_sum = 0
    column_sum = 0
    for column in columns, row in rows
        if matches(frame[row, column, 1], frame[row, column, 2], frame[row, column, 3])
            pixels += 1
            row_sum += row
            column_sum += column
        end
    end
    pixels > 0 || throw(ArgumentError("No $marker marker pixels inside the MuJoCo camera region"))
    return LifeAI._mujoco_overhead_targets(
        (column_sum / pixels - 0.5) / width, (row_sum / pixels - 0.5) / height, height, width,
        CAMERA_WORLD_HEIGHT - TARGET_WORLD_HEIGHT, CAMERA_VERTICAL_FOV_DEGREES, JOINT_TRAVEL_METRES,
    )
end

push_distance_metres(first, second) =
    JOINT_TRAVEL_METRES * hypot(first[1] - second[1], first[2] - second[2])

function no_contact_push_target(robot, puck, goal, step)
    if step == 1
        dx, dy = goal[1] - puck[1], goal[2] - puck[2]
        distance = hypot(dx, dy)
        distance > 0 || throw(ArgumentError("Puck and goal markers coincide"))
        nx, ny = -dy / distance, dx / distance
        side = (robot[1] - puck[1]) * nx + (robot[2] - puck[2]) * ny >= 0 ? 1 : -1
        offset = side * 0.12 / JOINT_TRAVEL_METRES
        joint1, joint2 = goal[1] + offset * nx, goal[2] + offset * ny
        all(value -> -1 <= value <= 1, (joint1, joint2)) ||
            throw(ArgumentError("No-contact waypoint is outside the MuJoCo workspace"))
        return (; phase=:bypass, joint1, joint2)
    end
    return (; phase=:robot_to_goal, joint1=goal[1], joint2=goal[2])
end

function verify_push_episode(python, task, probe::Symbol)
    episode_id = "mujoco-visual-push-$task-$(String(probe))"
    env = MuJoCoVisualEnvironment(worker_command(python, task); task_id=task, timeout_seconds=10)
    try
        interlock = Ref(false)
        adapter = SafeEnvironmentAdapter(env; adapter_id=episode_id,
            external_interlock=() -> (interlock[], "MuJoCo push validation interlock asserted"))
        decisions = NamedTuple[]
        observed_goal = Ref{Union{Nothing,NTuple{2,Float64}}}(nothing)

        policy = function (messages, observation, step)
            probe === :interlock && step == 2 && (interlock[] = true)
            frame = messages[end].content[1].image
            robot = push_marker_joint(frame, :robot)
            puck = push_marker_joint(frame, :puck)
            if observed_goal[] === nothing
                observed_goal[] = push_marker_joint(frame, :goal)
            end
            goal = observed_goal[]
            plan = probe === :no_contact ? no_contact_push_target(robot, puck, goal, step) :
                LifeAI._mujoco_push_target(robot, puck, goal; contact_radius=PUSH_CONTACT_RADIUS)
            push!(decisions, (; step, frame_sha256=observation.frame_sha256, robot, puck, goal, plan))
            return LifeAI._mujoco_push_response(plan)
        end

        return mktempdir() do temp
            store = load_agent_memory_store(joinpath(temp, "memory.jsonl"); create=true)
            max_steps = probe === :no_contact ? 2 : 12
            trace = run_embodied_vla_episode(adapter, policy; episode_id, media_mode=:image,
                max_steps, fps=CAMERA_FPS, memory_store=store)
            audit = JSON3.read(trace.audit_payload)
            trace_verified = verify_embodied_vla_trace(trace)
            audit_receipt = verify_safe_adapter_audit(audit)
            step_statuses = [step.outcome === nothing ? "missing" : String(step.outcome.status)
                for step in trace.steps]
            executed = count(step -> step.outcome !== nothing && step.outcome.status === :executed &&
                step.outcome.transition !== nothing && step.outcome.transition.accepted, trace.steps)
            final_frame = trace.final_observation.frame_rgb
            final_robot = push_marker_joint(final_frame, :robot)
            final_puck = push_marker_joint(final_frame, :puck)
            initial_puck, goal = first(decisions).puck, observed_goal[]
            return (; task, probe, trace.success, trace.terminal, trace.estop_active,
                steps=length(trace.steps), executed, step_statuses, decisions,
                puck_displacement_metres=push_distance_metres(initial_puck, final_puck),
                initial_puck_goal_metres=push_distance_metres(initial_puck, goal),
                final_puck_goal_metres=push_distance_metres(final_puck, goal),
                final_robot_goal_metres=push_distance_metres(final_robot, goal),
                trace.memory_written, memory_records=length(store.records),
                final_robot, final_puck, final_frame_sha256=trace.final_observation.frame_sha256,
                final_state_sha256=trace.final_observation.observation.state_sha256,
                final_environment_step=trace.final_observation.observation.step,
                trace_sha256=trace.sha256, trace_verified, audit_receipt, audit)
        end
    finally
        close(env)
    end
end

function verify_push_outcomes(episodes, no_contact, interlock)
    for episode in (episodes..., no_contact, interlock)
        episode.trace_verified && episode.audit_receipt.verified_outcomes == episode.steps ||
            error("MuJoCo push trace or audit could not be verified for $(episode.task)/$(episode.probe)")
    end
    for episode in episodes
        episode.success && episode.terminal && !episode.estop_active &&
            episode.executed == episode.steps >= 2 && episode.memory_written && episode.memory_records == 1 ||
            error("MuJoCo push did not reach a clean simulator success for $(episode.task)")
        episode.initial_puck_goal_metres > PUSH_GOAL_RADIUS_METRES &&
            episode.final_puck_goal_metres <= PUSH_GOAL_RADIUS_METRES + 0.005 &&
            episode.puck_displacement_metres > 0.06 ||
            error("MuJoCo camera did not verify puck displacement for $(episode.task)")
    end
    !no_contact.success && !no_contact.estop_active && !no_contact.memory_written &&
        no_contact.memory_records == 0 && no_contact.executed == 2 &&
        no_contact.final_robot_goal_metres <= PUSH_GOAL_RADIUS_METRES &&
        no_contact.final_puck_goal_metres > PUSH_GOAL_RADIUS_METRES &&
        no_contact.puck_displacement_metres <= 0.005 ||
        error("MuJoCo robot-only goal approach did not verify the contact-push predicate")
    !interlock.success && interlock.estop_active && interlock.audit_receipt.estop_active &&
        !interlock.memory_written && interlock.memory_records == 0 && interlock.executed == 1 &&
        interlock.step_statuses == ["executed", "estopped"] && interlock.final_environment_step == 1 &&
        last(interlock.decisions).frame_sha256 == interlock.final_frame_sha256 &&
        interlock.puck_displacement_metres <= 0.005 ||
        error("MuJoCo push interlock did not freeze the second action and prevent memory write")
    return nothing
end

function main_push(args)
    length(args) in (1, 2) || error("Usage: verify_mujoco_visual_push.jl REPORT_JSON [PYTHON]")
    output_path = abspath(args[1])
    python = length(args) == 2 ? args[2] : "python3"
    episodes = [verify_push_episode(python, task, :none) for task in PUSH_CAMERA_TASKS]
    no_contact = verify_push_episode(python, first(PUSH_CAMERA_TASKS), :no_contact)
    interlock = verify_push_episode(python, first(PUSH_CAMERA_TASKS), :interlock)
    successes = count(episode -> episode.success, episodes)
    report = (; schema_version=1, julia=string(VERSION), policy="rgb_centroids",
        physics_step_seconds=PHYSICS_STEP_SECONDS, physics_substeps=PHYSICS_SUBSTEPS, fps=CAMERA_FPS,
        goal_radius_metres=PUSH_GOAL_RADIUS_METRES, successes, episode_count=length(episodes),
        episodes, no_contact, interlock)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        println(io, JSON3.write(report))
    end
    verify_push_outcomes(episodes, no_contact, interlock)
    println("MuJoCo contact push: $successes/$(length(episodes)); no-contact and interlock verified")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_push(ARGS)
end
