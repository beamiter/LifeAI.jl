#!/usr/bin/env julia
# Visible detections only. The association stage never receives masks, known
# object counts at a particular time, synthetic positions or sequence names.
include(joinpath(@__DIR__, "track_qwen3_vl_occlusion_cuda.jl"))
include(joinpath(@__DIR__, "verify_qwen3_vl_static_cache_cuda.jl"))

const VISIBLE_PROMPT = visible_prompt("yellow square")

function occlusion_frame(name, t)
    frame = Array{UInt8}(undef, 128, 160, 3)
    frame .= reshape(UInt8[32, 48, 96], 1, 1, 3)
    y1, y2 = name == "cross" ? (54, 54) : (22, 90)
    for (x, y) in ((10 + 4t, y1), (134 - 4t, y2))
        frame[y+1:y+16, x+1:x+16, :] .= reshape(UInt8[255, 210, 40], 1, 1, 3)
    end
    shutter = reshape(UInt8[108, 108, 108], 1, 1, 3)
    if name == "single_gap"
        14 <= t <= 16 && (frame[1:64, 41:120, :] .= shutter)
        22 <= t <= 23 && (frame[65:128, 21:100, :] .= shutter)
    elseif (name == "both_gap" && 13 <= t <= 15) ||
           (name == "cross" && 14 <= t <= 17) ||
           (name == "too_long" && 12 <= t <= 17)
        frame[:, 41:120, :] .= shutter
    end
    return frame
end

function occlusion_trial(model, cache, out, name)
    path = joinpath(out, name * ".mp4")
    frames = [occlusion_frame(name, i) for i in 0:31]
    qwen3_vl_encode_video_file(path, frames; fps=4.0)
    video = qwen3_vl_decode_video_file(path; min_frames=32, max_frames=32)
    video.frame_indices == collect(0:31) || error("incorrect decode timeline")
    for (a,b) in zip(video.frames, frames)
        (a[:,:,2] .> 160) == (b[:,:,2] .> 160) || error("corrupted foreground")
    end
    trace = track_visible_pair(model, cache, video, name, VISIBLE_PROMPT)
    (; records, result, reason) = trace
    report = (; name, records, result, reason, inference_sha256=trace.script_sha256, clip_sha256=_static_file_sha256(path),
        prompt=VISIBLE_PROMPT, script_sha256=_static_file_sha256(@__FILE__),
        association_sha256=_static_file_sha256(joinpath(@__DIR__, "qwen3_vl_occlusion.jl")),
        device=CUDA.name(CUDA.device()), model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"],
        dtype="bfloat16", max_gap=4, max_distance=250.0, min_margin=20.0,
        source_masks_exact=true, frame_count=32, width=160, height=128)
    open(joinpath(out, name * ".json"), "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
    println((name, reason, isnothing(result) ? nothing : result.reacquired))
    flush(stdout)
end

function occlusion_main(args)
    length(args) == 2 || error("usage: MODEL_DIR OUTPUT_DIR")
    dir, out = args
    CUDA.functional() || error("CUDA required")
    mkpath(out)
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    m = (; vision=load_hf_qwen3_vl_vision_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        decoder=load_hf_qwen3_vl_text_parameters(dir; target_dtype=BFloat16, to_device=CUDA.cu),
        tokenizer=load_hf_qwen3_vl_tokenizer(dir))
    cache = init_qwen3_vl_batch_static_kv_cache(m.decoder; capacity=768, batch_size=4)
    for name in ("cross", "single_gap", "both_gap", "too_long")
        occlusion_trial(m, cache, out, name)
        GC.gc(true)
        CUDA.reclaim()
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && occlusion_main(ARGS)
