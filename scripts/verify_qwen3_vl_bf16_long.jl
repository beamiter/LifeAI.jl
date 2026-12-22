#!/usr/bin/env julia
# Chapter 161. Save the exact CUDA conditioning sequence and every vocabulary
# vector for the independent CPU reference. Never use an EOS-shortened trace.
include(joinpath(@__DIR__, "verify_qwen3_vl_long_video_cuda.jl"))

function long_trace(m, messages, mode, steps)
    result = run_vl(m, messages, mode, steps)
    length(result.generated_ids) == length(result.trace) == steps || error("short trace")
    result.cache.position == length(result.prompt_ids) + steps - 1 || error("invalid position")
    all(t -> eltype(t.logits) == Float32 && length(t.logits) == 151936 &&
        argmax(t.logits) == t.token_id, result.trace) || error("invalid full-vocabulary trace")
    signature = (; prompt_ids=result.prompt_ids .- 1, generated_ids=result.generated_ids .- 1,
        logits_sha256=array_digest(t.logits for t in result.trace),
        valid_kv_sha256=kv_digest(result.cache), position=result.cache.position,
        rope_delta=result.cache.rope_delta)
    return signature, result
end

function capture_long_trace(m, out, name, messages, shared, steps, baseline)
    @info "Starting BF16 trace" name steps
    flush(stderr)
    signature, dynamic = long_trace(m, messages, :dynamic, steps)
    previous = baseline["signature"]
    n = Int(baseline["steps"])
    signature.generated_ids[1:n] == Int.(previous["generated_ids"]) .- 1 ||
        error("historical greedy prefix differs")
    array_digest((dynamic.prompt_ids,)) == previous["prompt_sha256"] ||
        error("historical prompt differs")
    array_digest(dynamic.trace[i].logits for i in 1:n) == previous["logits_sha256"] ||
        error("historical logits differ")
    open(joinpath(out, "$name.f32"), "w") do io
        for t in dynamic.trace
            write(io, t.logits)
        end
    end
    _static_file_sha256(joinpath(out, "$name.f32")) == signature.logits_sha256 ||
        error("trace serialization mismatch")
    GC.gc(true)
    CUDA.reclaim()
    other, reused = long_trace(m, messages, shared, steps)
    signature == other || error("dynamic and static logits or KV mismatch for $name")
    reused.cache === shared || error("static cache was replaced")
    @info "Matched both paths" name signature.position
    flush(stderr)
    return (; name, signature..., historical_steps=n, dynamic_reused_exact=true)
end

function bf16_long_main(args)
    length(args) == 3 || error("usage: MODEL_DIR SQUARE_MP4 OUTPUT_DIR")
    dir, clip, out = args
    CUDA.functional() || error("CUDA is required")
    ENDIAN_BOM == 0x04030201 || error("requires a little-endian host")
    mkpath(out)
    baseline_file = joinpath(@__DIR__, "..", "benchmark_results", "qwen3_vl_long_video", "summary.json")
    base = JSON3.read(read(baseline_file, String))["results"]["bfloat16"]
    _static_file_sha256(clip) == base["file_sha256"] || error("unexpected Chapter 157 clip")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    m = load_vl(dir, BFloat16)
    eltype(m.text.embedding) == eltype(m.vision.patch_weight) == BFloat16 || error("wrong dtype")
    steps = 128
    video = qwen3_vl_decode_video_file(clip; target_fps=4.0, max_frames=128)
    length(video.frames) == 128 || error("incomplete video")
    rgb_path = joinpath(out, "video128.rgb")
    open(rgb_path, "w") do io
        for frame in video.frames
            write(io, permutedims(frame, (3, 2, 1)))
        end
    end
    prompts = base["measurements"]
    capacity = Int(prompts["video128"]["signature"]["prompt_tokens"]) + steps - 1
    shared = init_qwen3_vl_static_kv_cache(m.text; capacity)
    buffers = kv_tensors(shared)
    pointers = pointer.(buffers)
    first = capture_long_trace(m, out, "two_images", pair_chat(), shared, steps, prompts["two_images"])
    second = capture_long_trace(m, out, "video128", video_chat(clip, 128), shared, steps, prompts["video128"])
    second.position == capacity || error("expected exact capacity")
    all(buffers .=== kv_tensors(shared)) && pointers == pointer.(kv_tensors(shared)) ||
        error("physical storage changed")
    enriched = merge(second, (; video.frame_indices, video.source_fps, video.total_frames,
        rgb_sha256=_static_file_sha256(rgb_path)))
    report = (; dtype="bfloat16", device=CUDA.name(CUDA.device()), julia=string(VERSION),
        cuda=string(pkgversion(CUDA)), token_id_base=0, steps, capacity, kv_buffers=length(buffers),
        model_sha256=base["model_sha256"], clip_sha256=base["file_sha256"],
        verifier_sha256=_static_file_sha256(@__FILE__), baseline_sha256=_static_file_sha256(baseline_file),
        results=[first, enriched])
    open(joinpath(out, "summary.json"), "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && bf16_long_main(ARGS)
