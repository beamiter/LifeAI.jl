#!/usr/bin/env julia

using CUDA
using BFloat16s: BFloat16

include("verify_mujoco_visual_push.jl")

const PUSH_IMAGE_SCALE = 4
const PUSH_MAX_STEPS = 6
const PUSH_MAX_NEW_TOKENS = 128
const PUSH_PROMPTS = (
    puck="Locate the magenta circular puck (pink disk) in the image. Output one bounding box as JSON with a bbox_2d field, in normalized coordinates from 0 to 1000.",
    goal="Locate the yellow circular target in the image. Output one bounding box as JSON with a bbox_2d field, in normalized coordinates from 0 to 1000.",
)

function bounded_push_roi(raw)
    x1, y1, x2, y2 = box = parse_qwen3_vl_grounding_box(raw)
    max(x2 - x1, y2 - y1) <= 250 || throw(ArgumentError("grounding box is too large for a push marker"))
    padding = 45
    region = (max(x1 - padding, 0), max(y1 - padding, 0), min(x2 + padding, 1000), min(y2 + padding, 1000))
    return (; box, region)
end

function grounded_push_decision(frame, raw)
    digest = LifeAI._sha256_hex(String(JSON3.write(raw)))
    evidence = "grounding_sha256=$digest"
    try
        puck_box = bounded_push_roi(raw.puck)
        goal_box = bounded_push_roi(raw.goal)
        robot = push_marker_joint(frame, :robot)
        puck = push_marker_joint(frame, :puck; bbox=puck_box.region)
        goal = push_marker_joint(frame, :goal; bbox=goal_box.region)
        plan = LifeAI._mujoco_push_target(robot, puck, goal; contact_radius=PUSH_CONTACT_RADIUS)
        call = LifeAI._mujoco_push_response(plan)
        return (; digest, grounding=(; puck_box, goal_box, robot, puck, goal, plan),
            response="$evidence\n$call", error=nothing)
    catch error
        error isa ArgumentError || rethrow()
        return (; digest, grounding=nothing, response=evidence, error=sprint(showerror, error))
    end
end

function verify_push_decisions(steps, frames, decisions)
    length(steps) == length(frames) == length(decisions) || return false
    return all(zip(steps, frames, decisions)) do (step, frame, entry)
        receipt = grounded_push_decision(frame, entry.raw)
        step.frame_sha256 == entry.frame_sha256 == LifeAI._visual_frame_sha256(frame) &&
            step.assistant_response == receipt.response &&
            all(key -> getproperty(receipt, key) == getproperty(entry, key), keys(receipt)) || return false
        receipt.grounding === nothing && return step.outcome === nothing
        step.outcome === nothing && return false
        action = step.outcome.request.action
        plan = receipt.grounding.plan
        return action.name == "set_joint_targets" && action.value == "$(plan.joint1),$(plan.joint2)"
    end
end

function run_grounded_push(python, task, model_policy)
    println("Starting MuJoCo contact push ", task)
    flush(stdout)
    env = MuJoCoVisualEnvironment(worker_command(python, task); task_id=task, timeout_seconds=10)
    try
        episode_id = "mujoco-grounded-push-$task"
        adapter = SafeEnvironmentAdapter(env; adapter_id=episode_id)
        initial = render_environment_rgb(env)
        initial_puck = push_marker_joint(initial, :puck)
        fixed_goal = push_marker_joint(initial, :goal)
        frames = Array{UInt8,3}[]
        decisions = NamedTuple[]
        policy = function (messages, observation, step)
            frame = copy(messages[end].content[1].image)
            image = repeat(frame; inner=(PUSH_IMAGE_SCALE, PUSH_IMAGE_SCALE, 1))
            puck_raw, goal_raw = map(values(PUSH_PROMPTS)) do prompt
                camera = Any[(role="user", content=Any[(type="image", image), (type="text", text=prompt)])]
                elapsed = @elapsed answer = model_policy(camera, observation, step)
                (answer=String(answer), elapsed)
            end
            raw = (puck=puck_raw.answer, goal=goal_raw.answer)
            decision = grounded_push_decision(frame, raw)
            push!(frames, frame)
            push!(decisions, (; observation.frame_sha256, raw,
                generation_seconds=(puck=puck_raw.elapsed, goal=goal_raw.elapsed), decision...))
            println("$task step $step ", JSON3.write((; raw, error=decision.error,
                plan=decision.grounding === nothing ? nothing : decision.grounding.plan)))
            flush(stdout)
            return decision.response
        end

        return mktempdir() do temp
            memory_store = load_agent_memory_store(joinpath(temp, "memory.jsonl"); create=true)
            trace = run_embodied_vla_episode(adapter, policy; episode_id, media_mode=:image,
                max_steps=PUSH_MAX_STEPS, fps=CAMERA_FPS, memory_store)
            audit = JSON3.read(trace.audit_payload)
            audit_receipt = verify_safe_adapter_audit(audit)
            final_puck = push_marker_joint(trace.final_observation.frame_rgb, :puck)
            statuses = [step.outcome === nothing ? nothing : step.outcome.status for step in trace.steps]
            executed = count(==(:executed), statuses)
            return (; task, trace.success, trace.terminal, trace.estop_active, trace.memory_written,
                memory_records=length(memory_store.records), steps=length(trace.steps), statuses, executed,
                initial_puck_goal_metres=push_distance_metres(initial_puck, fixed_goal),
                final_puck_goal_metres=push_distance_metres(final_puck, fixed_goal),
                puck_displacement_metres=push_distance_metres(initial_puck, final_puck),
                final_environment_step=trace.final_observation.observation.step,
                final_frame_sha256=trace.final_observation.frame_sha256, trace_sha256=trace.sha256,
                trace_verified=verify_embodied_vla_trace(trace),
                audit_verified=audit_receipt.verified_outcomes == count(!isnothing, statuses),
                decisions_verified=verify_push_decisions(trace.steps, frames, decisions), decisions, audit)
        end
    finally
        close(env)
    end
end

function main_push_cuda(args)
    length(args) in (2, 3) ||
        error("Usage: verify_mujoco_visual_push_cuda.jl MODEL_DIR REPORT_JSON [PYTHON]")
    model_dir = abspath(args[1])
    report_path = abspath(args[2])
    python = length(args) == 3 ? args[3] : "python3"

    CUDA.functional() || error("CUDA is not functional")
    device = CUDA.name(CUDA.device())
    println("Loading Qwen3-VL BF16 on ", device)
    flush(stdout)
    processor_spec = load_hf_qwen3_vl_processor_config(joinpath(model_dir, "preprocessor_config.json"))
    tokenizer = load_hf_qwen3_vl_tokenizer(model_dir)
    vision = load_hf_qwen3_vl_vision_parameters(model_dir; target_dtype=BFloat16, to_device=CUDA.cu)
    text = load_hf_qwen3_vl_text_parameters(model_dir; target_dtype=BFloat16, to_device=CUDA.cu)
    cache = init_qwen3_vl_static_kv_cache(text; capacity=1024)
    model_policy = qwen3_vl_embodied_policy(vision, text, tokenizer;
        processor_spec, cache, strategy=:greedy, max_new_tokens=PUSH_MAX_NEW_TOKENS)
    println("Model and static cache loaded")
    flush(stdout)

    episodes = [run_grounded_push(python, task, model_policy) for task in PUSH_CAMERA_TASKS]
    successes = count(episode -> episode.success, episodes)
    report = (; schema_version=1, julia=string(VERSION), device, model_dir, dtype="BFloat16",
        policy="vlm_boxes_and_calibrated_contact_plan", prompts=PUSH_PROMPTS, image_scale=PUSH_IMAGE_SCALE,
        max_steps=PUSH_MAX_STEPS, max_new_tokens=PUSH_MAX_NEW_TOKENS, contact_radius=PUSH_CONTACT_RADIUS,
        goal_radius_metres=PUSH_GOAL_RADIUS_METRES, episode_count=length(episodes), successes, episodes)
    mkpath(dirname(report_path))
    open(report_path, "w") do io
        println(io, JSON3.write(report))
    end
    all(episodes) do episode
        episode.trace_verified && episode.audit_verified && episode.decisions_verified &&
            episode.executed == episode.final_environment_step
    end || error("MuJoCo push trace, action audit, or grounding evidence failed verification")
    println("Qwen3-VL contact push: $successes/$(length(episodes)). Report: $report_path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        main_push_cuda(ARGS)
    catch error
        print(stderr, "MuJoCo push CUDA verification failed: ")
        showerror(stderr, error)
        println(stderr)
        exit(1)
    end
end
