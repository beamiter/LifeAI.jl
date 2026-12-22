#!/usr/bin/env julia
# Two similar targets. Never infer a missing box from a velocity estimate.
include(joinpath(@__DIR__, "track_qwen3_vl_motion_cuda.jl"))
include(joinpath(@__DIR__, "qwen3_vl_occlusion.jl"))
include(joinpath(@__DIR__, "qwen3_vl_pair_tracking.jl"))

function visible_prompt(target; plural=target * "s")
    isempty(strip(target)) && throw(ArgumentError("target must not be empty"))
    return "Locate all visible $plural in the image. Return a JSON array with a bbox_2d field for each visible $target, in coordinates from 0 to 1000. If no $target is visible, return []. Output only JSON."
end

function visible_boxes(raw)
    # Explicit abstention is distinct from malformed JSON or duplicate detections.
    occursin(r"\A\s*(?:\[\s*\]|\x60\x60\x60(?:json)?[ \t]*\r?\n\s*\[\s*\]\s*\r?\n\x60\x60\x60)\s*\z"i, raw) &&
        return NTuple{4,Int}[]
    boxes = try
        parse_qwen3_vl_grounding_boxes(raw)
    catch err
        err isa ArgumentError || rethrow()
        nothing
    end
    return boxes === nothing || length(boxes) > 2 ? nothing : boxes
end

function track_visible_pair(model, cache, video, name, prompt; max_gap=4, max_area_ratio=nothing)
    records = NamedTuple[]
    for start in 1:4:length(video.frames)
        ids = start:min(start+3, length(video.frames))
        answers = localize_frames(model, video.frames[ids], prompt, cache; max_new_tokens=128)
        for (i, raw) in zip(ids, answers)
            boxes = visible_boxes(raw)
            retry = nothing
            if boxes === nothing
                image = reverse(video.frames[i]; dims=2)
                retry = only(localize_frames(model, [image], prompt, cache; max_new_tokens=128))
                detected = visible_boxes(retry)
                detected === nothing || (boxes = unmirror_boxes(detected))
            end
            frame = video.frame_indices[i]
            push!(records, (; frame, raw, retry, boxes))
            println((name, frame, boxes, retry !== nothing))
        end
        flush(stdout)
    end
    reason = nothing
    result = if any(r -> r.boxes === nothing, records)
        reason = "invalid detection response"
        nothing
    else
        detections = [r.boxes for r in records]
        try
            res = associate_occluded_pairs(video.frame_indices, detections; max_gap, max_area_ratio)
            alternate = [isodd(i) ? reverse(d) : d for (i, d) in enumerate(detections)]
            other = associate_occluded_pairs(video.frame_indices, alternate; max_gap, max_area_ratio)
            res.tracks == other.tracks || error("track identity depends on box order")
            res
        catch err
            err isa ArgumentError || rethrow()
            reason = sprint(showerror, err)
            nothing
        end
    end
    return (; name, prompt, records, result, reason, max_gap, max_area_ratio,
            max_distance=250.0, min_margin=20.0, video.source_fps, video.total_frames,
            width=video.width, height=video.height,
            script_sha256=bytes2hex(open(sha256, @__FILE__)),
            association_sha256=bytes2hex(open(sha256, joinpath(@__DIR__, "qwen3_vl_occlusion.jl"))))
end

function occlusion_track_main(args)
    length(args) in 4:5 || error("usage: MODEL_DIR VIDEO SINGULAR_TARGET OUT_JSON [MAX_AREA_RATIO]")
    dir, path, target, out = args[1:4]
    ratio = length(args) == 5 ? parse(Float64, args[5]) : nothing
    ratio === nothing || isfinite(ratio) && ratio >= 1 || error("invalid maximum area ratio")
    !ispath(out) || error("choose a new output path")
    prompt = visible_prompt(target)
    video = qwen3_vl_decode_video_file(path; min_frames=32, max_frames=32)
    CUDA.functional() || error("CUDA required")
    m = (; vision=load_hf_qwen3_vl_vision_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        decoder=load_hf_qwen3_vl_text_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        tokenizer=load_hf_qwen3_vl_tokenizer(dir))
    cache = init_qwen3_vl_batch_static_kv_cache(m.decoder; capacity=768, batch_size=4)
    trace = track_visible_pair(m, cache, video, basename(path), prompt; max_area_ratio=ratio)
    open(out, "w") do io
        JSON3.pretty(io, merge(trace,(; clip_sha256=bytes2hex(open(sha256, path)))))
        println(io)
    end
    trace.result === nothing && error("trajectory rejected: $(trace.reason)")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && occlusion_track_main(ARGS)
