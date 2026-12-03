#!/usr/bin/env julia

using CUDA
using BFloat16s: BFloat16
using JSON3
using LifeAI

include("verify_mujoco_visual_vla.jl")

const GANTRY_MAX_STEPS = 4
const GANTRY_MAX_NEW_TOKENS = 128
const GANTRY_SYSTEM_PROMPT = """
You control a Cartesian gantry viewed from above. Move the teal end effector onto
the center of the yellow goal. Estimate the yellow center in the 96 × 96 image.
The origin is at pixel (47.5, 47.5) measured from the top left. Joint 1 increases
rightward and joint 2 increases upward. A displacement of 25 pixels from the
origin is about one normalized joint unit. Use absolute target coordinates, so
the current position of the teal marker does not change the coordinate origin.
Reply with exactly one set_joint_targets tool call, with numeric joint1 and
joint2 in [-1, 1]. The executor supplies the idempotency key.
"""
const GANTRY_IMAGE_PROMPT = "Use this camera image to choose the joint targets that reach the yellow goal."
const GANTRY_GROUNDING_PROMPT = "Locate the yellow circular target in the image. Output one bounding box as JSON with a bbox_2d field, in normalized coordinates from 0 to 1000."
const GANTRY_HELDOUT_TASKS = ("reach01", "reach02", "reach03", "reach04", "reach05", "reach06")

function project_gantry_response(response, image_size)
    return LifeAI._mujoco_grounded_reach(response, image_size;
        camera_distance=CAMERA_WORLD_HEIGHT - TARGET_WORLD_HEIGHT,
        vertical_fov_degrees=CAMERA_VERTICAL_FOV_DEGREES, joint_travel=JOINT_TRAVEL_METRES)
end

function verified_grounding(steps, observations)
    length(steps) == length(observations) || return false
    return all(zip(steps, observations)) do (step, observation)
        plan = project_gantry_response(observation.raw, observation.image_size)
        step.frame_sha256 == observation.frame_sha256 &&
            step.assistant_response == observation.response &&
            all(key -> getproperty(plan, key) == getproperty(observation, key), keys(plan)) || return false
        plan.controls === nothing && return step.outcome === nothing
        step.outcome === nothing && return false
        action = step.outcome.request.action
        joint1, joint2 = plan.controls
        return action.name == "set_joint_targets" && action.value == "$joint1,$joint2"
    end
end

function run_camera_vlm(python, task, build_policy; grounding_scale=nothing, split="original")
    grounded = grounding_scale !== nothing
    println("Starting MuJoCo camera scene ", task, grounded ? " (grounding ×$grounding_scale)" : " (direct)")
    flush(stdout)
    env = MuJoCoVisualEnvironment(worker_command(python, task); task_id=task, timeout_seconds=10)
    try
        episode_id = grounded ? "mujoco-grounded-$grounding_scale-$task" : "mujoco-qwen3-vl-$task"
        adapter = SafeEnvironmentAdapter(env; adapter_id=episode_id)
        registry = safe_visual_tool_registry(adapter)
        model_policy = build_policy(grounded ? nothing : qwen3_tool_specs(registry))
        generation_seconds = Float64[]
        grounding_observations = NamedTuple[]
        policy = function (messages, observation, step)
            media = messages[end].content[1]
            if grounded
                frame = media.image
                image = grounding_scale == 1 ? frame : repeat(frame; inner=(grounding_scale, grounding_scale, 1))
                camera_only = Any[(role="user", content=Any[
                    (type="image", image), (type="text", text=GANTRY_GROUNDING_PROMPT),
                ])]
            else
                camera_only = Any[
                    (role="system", content=GANTRY_SYSTEM_PROMPT),
                    (role="user", content=Any[media, (type="text", text=GANTRY_IMAGE_PROMPT)]),
                ]
            end
            elapsed = @elapsed response = model_policy(camera_only, observation, step)
            push!(generation_seconds, elapsed)
            println("Task $task, step $step model output: ", repr(response))
            flush(stdout)
            grounded || return response
            image_size = size(frame)[1:2]
            grounding = project_gantry_response(response, image_size)
            push!(grounding_observations,
                (; frame_sha256=observation.frame_sha256, image_size, raw=response, grounding...))
            return grounding.response
        end
        trace = run_embodied_vla_episode(adapter, policy; episode_id, media_mode=:image,
            max_steps=GANTRY_MAX_STEPS, tool_registry=registry)
        audit = JSON3.read(trace.audit_payload)
        steps = map(trace.steps) do step
            outcome = step.outcome
            transition = outcome === nothing ? nothing : outcome.transition
            return (;
                step.step_index,
                assistant_response=step.assistant_response,
                step.parsed_tool_name,
                step.idempotency_key,
                status=outcome === nothing ? nothing : outcome.status,
                action=transition === nothing ? nothing : transition.action.value,
                accepted=transition !== nothing && transition.accepted,
                step.error,
                step.frame_sha256,
            )
        end
        audit_summary = verify_safe_adapter_audit(audit)
        audit_verified = audit_summary.verified_outcomes == count(step -> step.status !== nothing, steps) &&
            audit_summary.estop_active == trace.estop_active
        grounding_verified = grounded ? verified_grounding(trace.steps, grounding_observations) : nothing
        return (; task, split, grounding_scale, trace.success, trace.terminal, trace.estop_active,
            step_count=length(steps), generation_seconds, steps, grounding_observations, grounding_verified,
            parsed_target_calls=count(step -> step.parsed_tool_name == "set_joint_targets", steps),
            executed_actions=count(step -> step.status === :executed, steps),
            replayed_actions=count(step -> step.status === :replayed, steps),
            accepted_steps=count(step -> step.accepted, steps),
            final_environment_step=trace.final_observation.observation.step,
            final_frame_sha256=trace.final_observation.frame_sha256,
            final_state_sha256=trace.final_observation.observation.state_sha256,
            trace_sha256=trace.sha256,
            trace_verified=verify_embodied_vla_trace(trace),
            audit_verified, audit_summary, audit)
    finally
        close(env)
    end
end

function main_cuda(args)
    grounded = !isempty(args) && last(args) == "--grounded"
    grounded && (args = args[1:end-1])
    length(args) in (2, 3) ||
        error("Usage: verify_mujoco_visual_vla_cuda.jl MODEL_DIR REPORT_JSON [PYTHON] [--grounded]")
    model_dir = abspath(args[1])
    report_path = abspath(args[2])
    python = length(args) == 3 ? args[3] : "python3"

    CUDA.functional() || error("CUDA is not functional")
    device = CUDA.name(CUDA.device())
    println("Loading Qwen3-VL BF16 on $device with ", Threads.nthreads(), " Julia threads")
    flush(stdout)
    processor_spec = load_hf_qwen3_vl_processor_config(joinpath(model_dir, "preprocessor_config.json"))
    tokenizer = load_hf_qwen3_vl_tokenizer(model_dir)
    println("Processor and tokenizer loaded")
    flush(stdout)
    vision = load_hf_qwen3_vl_vision_parameters(model_dir; target_dtype=BFloat16, to_device=CUDA.cu)
    println("Vision weights loaded")
    flush(stdout)
    text = load_hf_qwen3_vl_text_parameters(model_dir; target_dtype=BFloat16, to_device=CUDA.cu)
    println("Text weights loaded")
    flush(stdout)
    cache = init_qwen3_vl_static_kv_cache(text; capacity=1024)

    println("Static KV cache initialized")
    flush(stdout)
    build_policy(tools) = qwen3_vl_embodied_policy(vision, text, tokenizer;
        processor_spec, cache, tools, strategy=:greedy, max_new_tokens=GANTRY_MAX_NEW_TOKENS)
    if grounded
        episodes = [run_camera_vlm(python, task, build_policy; grounding_scale=4, split)
            for (split, tasks) in (("original", CAMERA_TASKS), ("heldout", GANTRY_HELDOUT_TASKS))
            for task in tasks]
        native_resolution = [run_camera_vlm(python, task, build_policy; grounding_scale=1)
            for task in CAMERA_TASKS]
    else
        episodes = [run_camera_vlm(python, task, build_policy) for task in CAMERA_TASKS]
        native_resolution = []
    end
    successes = count(episode -> episode.success, episodes)
    report = (; schema_version=2, julia=string(VERSION), device, model_dir, dtype="BFloat16",
        policy=grounded ? "host_projected_bbox" : "direct_tool_call",
        media_mode="image", max_steps=GANTRY_MAX_STEPS, max_new_tokens=GANTRY_MAX_NEW_TOKENS,
        system_prompt=grounded ? nothing : GANTRY_SYSTEM_PROMPT,
        image_prompt=grounded ? GANTRY_GROUNDING_PROMPT : GANTRY_IMAGE_PROMPT,
        successes, episode_count=length(episodes), episodes, native_resolution)
    mkpath(dirname(report_path))
    open(report_path, "w") do io
        println(io, JSON3.write(report))
    end
    all(vcat(episodes, native_resolution)) do episode
        episode.trace_verified && episode.audit_verified && episode.grounding_verified !== false
    end || error("A MuJoCo camera trace, audit, or grounding receipt could not be verified")
    println("Qwen3-VL reached $successes/$(length(episodes)) MuJoCo goals. Report: $report_path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        main_cuda(ARGS)
    catch error
        print(stderr, "MuJoCo CUDA verification failed: ")
        showerror(stderr, error)
        println(stderr)
        exit(1)
    end
end
