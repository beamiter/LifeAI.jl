#!/usr/bin/env julia
# Two visible objects of one class. The model never sees frame numbers,
# trajectory labels or coordinates. Report missing boxes instead of filling gaps.
include(joinpath(@__DIR__, "track_qwen3_vl_motion_cuda.jl"))
include(joinpath(@__DIR__, "qwen3_vl_pair_tracking.jl"))

function pair_boxes(raw)
    try
        return parse_qwen3_vl_grounding_boxes(raw; expected_count=2)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end

function pair_motion(indices, boxes)
    association = associate_box_pairs(indices, boxes)
    # Identity assignment must not depend on a model consistently listing one
    # of the objects first. Flip the order on alternate frames and replay.
    shuffled = [isodd(i) ? reverse(pair) : pair for (i, pair) in enumerate(boxes)]
    associate_box_pairs(indices, shuffled).tracks == association.tracks ||
        error("assignment changed under permutation")
    motion = map(association.tracks) do track
        x = [(box[1] + box[3]) / 2 for box in track]
        y = [(box[2] + box[4]) / 2 for box in track]
        (; horizontal=motion_turns(indices, x), vertical=motion_turns(indices, y))
    end
    return (; association..., motion, permutation_check=true)
end

function track_pair(model, path, target, out, shared; n=32, batch_size=4)
    clip = qwen3_vl_decode_video_file(path; min_frames=n, max_frames=n)
    instructions = "Return a JSON array of objects with a bbox_2d field for each, in normalized coordinates from 0 to 1000. Output only JSON."
    prompt = "Locate all $target in the image. $instructions"
    retry_prompt = "Locate both $target in this image. $instructions"
    records = NamedTuple[]
    for start in 1:batch_size:length(clip.frames)
        ids = start:min(start + batch_size - 1, length(clip.frames))
        raw = localize_frames(model, clip.frames[ids], prompt, shared; max_new_tokens=128)
        for (i, first_answer) in zip(ids, raw)
            boxes = pair_boxes(first_answer)
            retry = mirrored = nothing
            if boxes === nothing
                retry = only(localize_frames(model, [clip.frames[i]], retry_prompt, shared; max_new_tokens=128))
                boxes = pair_boxes(retry)
            end
            # A model can repeat a valid box twice even on a second pass.
            # One horizontal reflection changes the visual input without
            # guessing a missing position or using information from other frames.
            if boxes === nothing
                flipped = reverse(clip.frames[i]; dims=2)
                mirrored = only(localize_frames(model, [flipped], retry_prompt, shared; max_new_tokens=128))
                reflected = pair_boxes(mirrored)
                reflected === nothing || (boxes = unmirror_boxes(reflected))
            end
            frame = clip.frame_indices[i]
            push!(records, (; frame, seconds=frame / clip.source_fps, first_answer, retry, mirrored, boxes))
            println((frame, boxes, retry !== nothing))
        end
        flush(stdout)
    end
    reason = nothing
    result = if any(r -> r.boxes === nothing, records)
        reason = "incomplete pair detection"
        nothing
    else
        try
            pair_motion(clip.frame_indices, [r.boxes for r in records])
        catch err
            err isa ArgumentError || rethrow()
            reason = sprint(showerror, err)
            nothing
        end
    end
    report = (; device=CUDA.name(CUDA.device()), dtype="bfloat16", target, prompt, retry_prompt,
        batch_size, clip.total_frames, clip.source_fps, script_sha256=bytes2hex(open(sha256, @__FILE__)),
        clip_sha256=bytes2hex(open(sha256, path)), records, result, reason)
    open(out, "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
    @info "Processed clip" path reason
    flush(stderr)
    return result !== nothing
end

function pair_main(args)
    length(args) >= 4 || error("usage: MODEL_DIR OUT_DIR PLURAL_TARGET VIDEO [VIDEO ...]")
    dir, out, target = args[1:3]
    isempty(strip(target)) && error("missing target class")
    paths = args[4:end]
    allunique(basename.(paths)) || error("video basenames must be unique")
    mkpath(out)
    CUDA.functional() || error("CUDA required")
    model = (; vision=load_hf_qwen3_vl_vision_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        decoder=load_hf_qwen3_vl_text_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        tokenizer=load_hf_qwen3_vl_tokenizer(dir))
    shared = init_qwen3_vl_batch_static_kv_cache(model.decoder; capacity=768, batch_size=4)
    ptrs = [(pointer(l.keys), pointer(l.values)) for l in shared.layers]
    complete = map(paths) do path
        ok = track_pair(model, path, target, joinpath(out, basename(path)*".json"), shared)
        ptrs == [(pointer(l.keys), pointer(l.values)) for l in shared.layers] || error("replaced storage")
        GC.gc(true)
        CUDA.reclaim()
        ok
    end
    all(complete) || error("some tracks were rejected, inspect the individual reports")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && pair_main(ARGS)
