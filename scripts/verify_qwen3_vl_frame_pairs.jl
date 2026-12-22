#!/usr/bin/env julia
# Chapter 162. Test the original motion question and a separate blind count
# question. Hold frame budget, model, prompt and decoding policy fixed.
include(joinpath(@__DIR__, "verify_qwen3_vl_long_video_cuda.jl"))

const COUNT_QUESTION = "视频中同时出现了几个黄色方块？只回答一个阿拉伯数字。"
const MOTION_QUESTION = "用一句中文描述视频里物体的运动。"
const PAIR_CASES = (
    (:original, 1), (:still, 1), (:slow, 1), (:fast, 1),
    (:still, 2), (:slow, 2), (:fast, 2), (:opposite, 2),
)

function count_frame(t, motion, objects)
    motion === :original && return moving_square(t)
    pixels = Array{UInt8}(undef, 96, 128, 3)
    pixels .= reshape(UInt8[32, 48, 96], 1, 1, 3)
    for obj in 1:objects
        # Separate lanes keep two objects visible through horizontal crossings.
        y = objects == 1 ? 39 : (obj == 1 ? 10 : 67)
        speed = motion === :still ? 0 : motion === :slow ? 1 : 5
        offset = motion === :opposite && obj == 2 ? 100 : 0
        x = 4 + abs(mod(t * speed + offset + 37, 200) - 100)
        pixels[y:y+19, x:x+19, :] .= reshape(UInt8[255, 210, 40], 1, 1, 3)
    end
    return pixels
end

function check_clip(path, motion, objects)
    full = qwen3_vl_decode_video_file(path; target_fps=8.0, max_frames=256)
    full.total_frames == length(full.frames) == 256 || error("wrong source length")
    for (t, frame) in enumerate(full.frames)
        # The source separates foreground and background by 162 green levels.
        expected = count_frame(t - 1, motion, objects)[:, :, 2] .> 150
        count(expected) == 400 * objects || error("overlapping foreground")
        (frame[:, :, 2] .> 150) == expected || error("decoded foreground differs at $t")
    end
    return _static_file_sha256(path)
end

function frame_request(m, path, sampling, n, question, steps, cache)
    item = (type="video", video=path, target_fps=4.0, max_frames=n, frame_sampling=sampling)
    messages = [(role="user", content=Any[item, (type="text", text=question)])]
    result = generate_hf_qwen3_vl(m.vision, m.text, m.tokenizer, messages;
        cache, max_new_tokens=steps, processor_spec=m.processor_spec,
        video_processor_spec=m.video_processor_spec, capture_logits=true)
    indices = qwen3_vl_sample_frame_indices(256; source_fps=8.0,
        target_fps=4.0, max_frames=n, frame_sampling=sampling)
    only(result.video_timestamps) == qwen3_vl_video_timestamps(indices, 8.0) ||
        error("timestamps lost source indices")
    vec(result.video_grid_thw) == [n ÷ 2, 6, 8] || error("unexpected grid")
    count(result.rope_layout.visual_mask) == 6 * n || error("visual budget changed")
    return (; sampling, frames=n, prompt_tokens=length(result.prompt_ids),
        visual_tokens=6*n, result.completion, ids=result.generated_ids .- 1,
        logits_sha256=array_digest(step.logits for step in result.trace))
end

function verify_pairs(args)
    length(args) == 3 || error("usage: MODEL_DIR ORIGINAL_MP4 OUT_DIR")
    dir, original, out = args
    mkpath(out)
    CUDA.functional() || error("CUDA required")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    source = joinpath(@__DIR__, "..", "benchmark_results", "qwen3_vl_long_video", "summary.json")
    _static_file_sha256(original) == JSON3.read(read(source, String))["results"]["bfloat16"]["file_sha256"] ||
        error("expected the Chapter 157 input")
    m = load_vl(dir, BFloat16)
    shared = init_qwen3_vl_static_kv_cache(m.text; capacity=1500)
    ptrs = pointer.(kv_tensors(shared))
    descriptions = NamedTuple[]
    counts = NamedTuple[]
    clips = Dict{String,String}()
    sampling_plans = NamedTuple[]
    for n in (16, 32, 64, 128), sampling in (:uniform, :adjacent_pairs)
        ids = qwen3_vl_sample_frame_indices(256; source_fps=8.0, target_fps=4.0,
            max_frames=n, frame_sampling=sampling)
        push!(sampling_plans, (; n, sampling, ids))
        result = frame_request(m, original, sampling, n, MOTION_QUESTION, 48, shared)
        # Compare all new sampler requests against a fresh dynamic cache.
        if sampling === :adjacent_pairs
            fresh = frame_request(m, original, sampling, n, MOTION_QUESTION, 48, :dynamic)
            result == fresh || error("dynamic and reused disagreement at $n frames")
        end
        push!(descriptions, result)
        println((n, sampling, result.completion))
        flush(stdout)
        GC.gc(true)
        CUDA.reclaim()
    end
    for (motion, objects) in PAIR_CASES
        key = "$(motion)_$objects"
        path = if motion === :original
            original
        else
            frames = [count_frame(t, motion, objects) for t in 0:255]
            qwen3_vl_encode_video_file(joinpath(out, "$key.mp4"), frames; fps=8.0)
        end
        clips[key] = check_clip(path, motion, objects)
        for n in (16, 32), sampling in (:uniform, :adjacent_pairs)
            result = frame_request(m, path, sampling, n, COUNT_QUESTION, 6, shared)
            # No extraction of digits out of a longer answer.
            correct = strip(result.completion) == string(objects)
            push!(counts, (; key, objects, correct, result...))
            println((key, n, sampling, result.completion, correct))
            flush(stdout)
        end
        pointer.(kv_tensors(shared)) == ptrs || error("storage changed")
        GC.gc(true)
        CUDA.reclaim()
    end
    report = (; device=CUDA.name(CUDA.device()), julia=string(VERSION), cuda=string(pkgversion(CUDA)),
        model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"], dtype="bfloat16",
        script_sha256=_static_file_sha256(@__FILE__), count_question=COUNT_QUESTION,
        motion_question=MOTION_QUESTION, token_id_base=0, clips, sampling_plans, descriptions, counts,
        all_source_masks_exact=true, paired_dynamic_reused_exact=true)
    open(joinpath(out, "summary.json"), "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && verify_pairs(ARGS)
