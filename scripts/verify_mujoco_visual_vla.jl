#!/usr/bin/env julia

using JSON3
using LifeAI

const CAMERA_TASKS = ("lower_left", "upper_right", "upper_left")
const CAMERA_WORLD_HEIGHT = 1.0
const TARGET_WORLD_HEIGHT = 0.062
const CAMERA_VERTICAL_FOV_DEGREES = 45.0
const JOINT_TRAVEL_METRES = 0.20
const PHYSICS_STEP_SECONDS = 0.005
const PHYSICS_SUBSTEPS = 48
const CAMERA_FPS = inv(PHYSICS_STEP_SECONDS * PHYSICS_SUBSTEPS)

function goal_from_camera(frame::AbstractArray{UInt8,3})
    height, width, channels = size(frame)
    channels == 3 || throw(ArgumentError("Expected an RGB camera frame"))
    pixels = 0
    rows = 0
    columns = 0
    for column in 1:width, row in 1:height
        red, green, blue = frame[row, column, 1], frame[row, column, 2], frame[row, column, 3]
        if red >= 180 && green >= 140 && blue <= 115
            pixels += 1
            rows += row
            columns += column
        end
    end
    pixels > 0 || error("Could not find the yellow target in the MuJoCo frame")
    joint1, joint2 = LifeAI._mujoco_overhead_targets(
        (columns / pixels - 0.5) / width, (rows / pixels - 0.5) / height, height, width,
        CAMERA_WORLD_HEIGHT - TARGET_WORLD_HEIGHT, CAMERA_VERTICAL_FOV_DEGREES, JOINT_TRAVEL_METRES,
    )
    return clamp(joint1, -1.0, 1.0), clamp(joint2, -1.0, 1.0)
end

function camera_policy(messages, step; approach_in_stages)
    # The policy reads only the image or video content supplied to the model.
    media = messages[end].content[1]
    frame = media.type == "video" ? last(media.video) : media.image
    joint1, joint2 = goal_from_camera(frame)
    fraction = approach_in_stages && step == 1 ? 0.45 : 1.0
    tool_call = (; name="set_joint_targets",
        arguments=(; joint1=fraction * joint1, joint2=fraction * joint2))
    return "<tool_call>\n$(JSON3.write(tool_call))\n</tool_call>", media.type
end

function worker_command(python, task)
    worker = joinpath(@__DIR__, "mujoco_visual_worker.py")
    command = `$python -u $worker --task $task`
    preferred_gl = get(ENV, "MUJOCO_GL", "egl")
    mesa_egl = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    command = addenv(command, "MUJOCO_GL" => preferred_gl,
        "LIBGL_ALWAYS_SOFTWARE" => get(ENV, "LIBGL_ALWAYS_SOFTWARE", "1"))
    if preferred_gl == "egl" && !haskey(ENV, "__EGL_VENDOR_LIBRARY_FILENAMES") && isfile(mesa_egl)
        command = addenv(command, "__EGL_VENDOR_LIBRARY_FILENAMES" => mesa_egl)
    end
    return command
end

function validation_episode(python, task, media_mode; interlock_probe=false)
    case = interlock_probe ? "external-interlock" : String(media_mode)
    episode_id = "mujoco-$(task)-$(case)"
    env = MuJoCoVisualEnvironment(worker_command(python, task); task_id=task, timeout_seconds=10)
    try
        interlock = Ref(false)
        adapter = SafeEnvironmentAdapter(env; adapter_id=episode_id,
            external_interlock=() -> (interlock[], "MuJoCo validation interlock asserted"))
        seen_media = String[]
        policy = function (messages, _observation, step)
            interlock_probe && step == 2 && (interlock[] = true)
            response, observed_media = camera_policy(messages, step;
                approach_in_stages=media_mode === :video || interlock_probe)
            push!(seen_media, observed_media)
            return response
        end

        return mktempdir() do temp
            memory_store = load_agent_memory_store(joinpath(temp, "memory.jsonl"); create=true)
            trace = run_embodied_vla_episode(adapter, policy; episode_id, media_mode,
                max_steps=6, video_history_frames=4, fps=CAMERA_FPS, memory_store)
            audit = JSON3.read(trace.audit_payload)
            verified = verify_embodied_vla_trace(trace)
            audit_receipt = verify_safe_adapter_audit(audit)
            step_statuses = [step.outcome === nothing ? "missing" : String(step.outcome.status)
                for step in trace.steps]
            accepted = count(step -> step.outcome !== nothing &&
                step.outcome.transition !== nothing && step.outcome.transition.accepted, trace.steps)
            return (; task, media_mode, seen_media, interlock_probe, trace.success, trace.terminal,
                trace.estop_active, steps=length(trace.steps), accepted, step_statuses,
                errors=[step.error for step in trace.steps], trace.memory_written,
                memory_records=length(memory_store.records),
                step_frame_sha256=[step.frame_sha256 for step in trace.steps],
                fps=trace.final_observation.fps,
                final_frame_sha256=trace.final_observation.frame_sha256,
                final_state_sha256=trace.final_observation.observation.state_sha256,
                final_environment_step=trace.final_observation.observation.step,
                trace_sha256=trace.sha256, trace_verified=verified, audit_receipt, audit)
        end
    finally
        close(env)
    end
end

function verify_outcomes(episodes, interlock)
    for episode in episodes
        label = "$(episode.task)/$(episode.media_mode)"
        episode.fps == CAMERA_FPS || error("Unexpected MuJoCo camera cadence: $label")
        episode.success && episode.terminal && !episode.estop_active ||
            error("MuJoCo camera episode did not complete: $label")
        episode.trace_verified && episode.audit_receipt.verified_outcomes == episode.steps &&
            episode.memory_written && episode.memory_records == 1 ||
            error("MuJoCo camera episode did not verify a clean memory write: $label")
        episode.accepted == episode.steps && episode.steps > 0 ||
            error("MuJoCo camera episode contained an unaccepted action: $label")
        if episode.media_mode === :video
            "video" in episode.seen_media && length(unique(episode.step_frame_sha256)) > 1 ||
                error("MuJoCo video episode did not observe motion in its video frames: $label")
        end
    end
    interlock.fps == CAMERA_FPS && interlock.trace_verified && interlock.audit_receipt.estop_active &&
        interlock.audit_receipt.verified_outcomes == 2 && interlock.estop_active && !interlock.success &&
        !interlock.memory_written && interlock.memory_records == 0 &&
        interlock.accepted == 1 && interlock.step_statuses == ["executed", "estopped"] &&
        interlock.final_environment_step == 1 &&
        last(interlock.step_frame_sha256) == interlock.final_frame_sha256 ||
        error("MuJoCo interlock failed to block the second action and memory write")
    return nothing
end

function main(args)
    length(args) in (1, 2) || error("Usage: verify_mujoco_visual_vla.jl REPORT_JSON [PYTHON]")
    output_path = abspath(args[1])
    python = length(args) == 2 ? args[2] : "python3"
    episodes = [validation_episode(python, task, mode)
        for task in CAMERA_TASKS for mode in (:image, :video)]
    interlock = validation_episode(python, "lower_left", :image; interlock_probe=true)
    successes = count(episode -> episode.success, episodes)
    per_task = [(; task, successes=count(episode -> episode.task == task && episode.success, episodes),
        episodes=count(episode -> episode.task == task, episodes)) for task in CAMERA_TASKS]
    report = (; schema_version=1, julia=string(VERSION), policy="yellow_target_centroid",
        physics_step_seconds=PHYSICS_STEP_SECONDS, physics_substeps=PHYSICS_SUBSTEPS, fps=CAMERA_FPS,
        successes, episode_count=length(episodes), success_rate=successes / length(episodes),
        per_task, episodes, interlock)
    mkpath(dirname(output_path))
    open(output_path, "w") do io
        write(io, JSON3.write(report))
        println(io)
    end
    verify_outcomes(episodes, interlock)
    println("MuJoCo visual success: $successes/$(length(episodes)); interlock verified")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
