#!/usr/bin/env julia
# Single-target video analysis. Each localization sees just one frame and the
# same target description. No ground-truth trajectory is passed to the model.
using LifeAI, CUDA, JSON3
using BFloat16s: BFloat16
using SHA: sha256
include(joinpath(@__DIR__, "qwen3_vl_motion.jl"))

function localize_frames(model, frames, prompt, shared; scale=3, max_new_tokens=64)
    chats = map(frames) do frame
        image = repeat(frame; inner=(scale, scale, 1))
        [(role="user", content=Any[(type="image", image), (type="text", text=prompt)])]
    end
    batch = generate_hf_qwen3_vl_batch(model.vision, model.decoder, model.tokenizer, chats;
        cache=shared, max_new_tokens)
    return [r.completion for r in batch.results]
end

function track_target(model, path, target, out; n=32, batch_size=4, threshold=120.0)
    isempty(strip(target)) && throw(ArgumentError("target description cannot be empty"))
    video = qwen3_vl_decode_video_file(path; min_frames=n, max_frames=n)
    prompt = "Locate the $target in the image. Output one bounding box as JSON with a bbox_2d field, in normalized coordinates from 0 to 1000."
    shared = init_qwen3_vl_batch_static_kv_cache(model.decoder; capacity=768, batch_size)
    records = NamedTuple[]
    for start in 1:batch_size:length(video.frames)
        ids = start:min(start + batch_size - 1, length(video.frames))
        answers = localize_frames(model, video.frames[ids], prompt, shared)
        for (i, raw) in zip(ids, answers)
            box = try
                parse_qwen3_vl_grounding_box(raw)
            catch err
                err isa ArgumentError || rethrow()
                nothing
            end
            frame = video.frame_indices[i]
            push!(records, (; frame, seconds=frame/video.source_fps, raw, box))
            println((frame, box))
        end
        flush(stdout)
    end
    # Do not bridge missing detections or invent boxes from the source pixels.
    complete = all(r -> !isnothing(r.box), records)
    axes = if complete
        map((1, 2)) do axis
            centers = [(r.box[axis] + r.box[axis+2]) / 2 for r in records]
            motion_turns(video.frame_indices, centers; threshold)
        end
    end
    report = (; clip_sha256=bytes2hex(open(sha256, path)), script_sha256=bytes2hex(open(sha256, @__FILE__)),
        device=CUDA.name(CUDA.device()), dtype="bfloat16", target, prompt, video.total_frames,
        video.source_fps, batch_size, threshold, complete, records,
        horizontal=complete ? axes[1] : nothing, vertical=complete ? axes[2] : nothing)
    open(out, "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
    complete || error("incomplete localization, see raw responses in $out")
    println((path, report.horizontal, report.vertical))
    flush(stdout)
end

function track_main(args)
    length(args) >= 4 || error("usage: MODEL_DIR OUTPUT_DIR TARGET VIDEO [VIDEO ...]")
    dir, out, target = args[1:3]
    inputs = args[4:end]
    names = basename.(inputs)
    allunique(names) || error("video basenames must be unique")
    mkpath(out)
    CUDA.functional() || error("CUDA required")
    model = (; vision=load_hf_qwen3_vl_vision_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        decoder=load_hf_qwen3_vl_text_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        tokenizer=load_hf_qwen3_vl_tokenizer(dir))
    for (path, name) in zip(inputs, names)
        track_target(model, path, target, joinpath(out, "$name.json"))
        GC.gc(true)
        CUDA.reclaim()
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && track_main(ARGS)
