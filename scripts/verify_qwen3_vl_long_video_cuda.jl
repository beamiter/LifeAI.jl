#!/usr/bin/env julia
# Run in an isolated process so that resetting pool high water marks is safe.
include(joinpath(@__DIR__, "verify_qwen3_vl_static_cache_cuda.jl"))
import SHA

function moving_square(t)
    rgb = Array{UInt8}(undef, 96, 128, 3)
    rgb[:, :, 1] .= 32
    rgb[:, :, 2] .= 48
    rgb[:, :, 3] .= 96
    x, y = 4 + abs(mod(t, 200) - 100), 4 + abs(mod(2t, 136) - 68)
    rgb[y:y+19, x:x+19, :] .= reshape(UInt8[255, 210, 40], 1, 1, 3)
    return rgb
end

function video_chat(path, n)
    return [(role="user", content=Any[
        (type="video", video=path, target_fps=n/32, min_frames=4, max_frames=n),
        (type="text", text="Describe the motion of the square in detail."),
    ])]
end

function pair_chat()
    return [(role="user", content=Any[
        (type="image", image=moving_square(12)),
        (type="image", image=moving_square(76)),
        (type="text", text="Compare the objects, their locations and the backgrounds in detail."),
    ])]
end

function load_vl(model, dtype)
    return (;
        vision=load_hf_qwen3_vl_vision_parameters(model; target_dtype=dtype, to_device=CUDA.cu),
        text=load_hf_qwen3_vl_text_parameters(model; target_dtype=dtype, to_device=CUDA.cu),
        tokenizer=load_hf_qwen3_vl_tokenizer(model),
        processor_spec=load_hf_qwen3_vl_processor_config(joinpath(model, "preprocessor_config.json")),
        video_processor_spec=load_hf_qwen3_vl_video_processor_config(joinpath(model, "video_preprocessor_config.json")),
    )
end

function run_vl(model, messages, cache, n)
    generate_hf_qwen3_vl(model.vision, model.text, model.tokenizer, messages;
        cache, max_new_tokens=n, stop_token_ids=Int[], capture_logits=true,
        processor_spec=model.processor_spec, video_processor_spec=model.video_processor_spec)
end

function array_digest(tensors)
    digest = SHA.SHA2_256_CTX()
    for a in tensors
        host = Array(a)
        all(isfinite, host) || error("non-finite tensor")
        SHA.update!(digest, reinterpret(UInt8, vec(host)))
    end
    return bytes2hex(SHA.digest!(digest))
end

kv_digest(cache) = array_digest(
    view(t, :, :, 1:cache.position, :) for layer in cache.layers for t in (layer.keys, layer.values))
kv_tensors(cache) = [t for layer in cache.layers for t in (layer.keys, layer.values)]

function measured_request(model, messages, cache, steps)
    GC.gc(true)
    CUDA.synchronize()
    CUDA.reclaim()
    pool = CUDA.memory_pool(CUDA.device())
    used = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_CURRENT)
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_RESERVED_MEM_HIGH, UInt64(0))
    r = run_vl(model, messages, cache, steps)
    CUDA.synchronize()
    peak = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)
    reserved = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
    0 < used <= peak <= reserved || error("invalid CUDA pool counters")
    length(r.generated_ids) == length(r.trace) == steps || error("short generation")
    r.cache.position == length(r.prompt_ids) + steps - 1 || error("invalid cache position")
    logits = array_digest(s.logits for s in r.trace)
    kv = kv_digest(r.cache)
    signature = (; prompt_tokens=length(r.prompt_ids), prompt_sha256=array_digest((r.prompt_ids,)),
        generated_ids=r.generated_ids, completion=r.completion, position=r.cache.position,
        rope_delta=r.cache.rope_delta, logits_sha256=logits, valid_kv_sha256=kv)
    return (; signature, memory=(; used_before=used, peak_used=peak,
        peak_reserved=reserved, additional_used=peak-used))
end

function verify_lengths(model, clip)
    cases = [(name="video16", messages=video_chat(clip, 16), frames=16, steps=8),
             (name="video128", messages=video_chat(clip, 128), frames=128, steps=8),
             (name="two_images", messages=pair_chat(), frames=0, steps=128)]
    prompt_lengths = map(cases) do case
        r = run_vl(model, case.messages, :dynamic, 0)
        if case.frames > 0
            vec(r.video_grid_thw) == [case.frames ÷ 2, 6, 8] || error("wrong video grid")
            length(only(r.video_timestamps)) == case.frames ÷ 2 || error("lost timestamps")
            count(r.rope_layout.visual_mask) == 6 * case.frames || error("lost visual tokens")
        else
            size(r.image_grid_thw, 2) == 2 || error("lost image")
        end
        length(r.prompt_ids)
    end
    capacity = maximum(prompt_lengths .+ [c.steps - 1 for c in cases])
    shared = init_qwen3_vl_static_kv_cache(model.text; capacity)
    tensors = kv_tensors(shared)
    ptrs = pointer.(tensors)
    length(unique(ptrs)) == 56 || error("unexpected KV allocation")
    # Compile both paths before capturing pool counters. The shared cache remains
    # allocated (and included in the baseline) in both modes.
    for mode in (:dynamic, shared)
        run_vl(model, cases[1].messages, mode, 2)
    end
    measurements = Dict{String,Any}()
    for case in cases
        @info "Measuring" case.name capacity
        dynamic = measured_request(model, case.messages, :dynamic, case.steps)
        reused = measured_request(model, case.messages, shared, case.steps)
        dynamic.signature == reused.signature || error("cache mismatch: $(case.name)")
        all(kv_tensors(shared) .=== tensors) && pointer.(kv_tensors(shared)) == ptrs ||
            error("cache storage changed")
        measurements[case.name] = (; sampled_frames=case.frames, steps=case.steps,
            dynamic=dynamic.memory, reused=reused.memory, reused.signature)
        @info "Matched" case.name dynamic.memory reused.memory
        if case.frames == 128
            shared.position == capacity || error("long request did not fill cache")
            try
                run_vl(model, case.messages, shared, case.steps + 1)
                error("accepted a one-token overflow")
            catch err
                err isa ArgumentError && occursin("existing static cache", err.msg) || rethrow()
            end
            shared.position == capacity && shared.rope_delta == reused.signature.rope_delta &&
                kv_digest(shared) == reused.signature.valid_kv_sha256 || error("overflow mutated cache")
        end
    end
    return (; capacity, kv_bytes=sum(sizeof, tensors), kv_buffers=length(ptrs),
        overflow_preserved_cache=true, dynamic_reused_exact=true, measurements)
end

function verify_long_main(args)
    length(args) == 3 || error("usage: MODEL_DIR OUTPUT_DIR float32|bfloat16")
    model, out, label = args
    dtype = Dict("float32"=>Float32, "bfloat16"=>BFloat16)[label]
    CUDA.functional() || error("CUDA is required")
    mkpath(out)
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(model, file)) == expected || error("unexpected $file")
    end
    clip = joinpath(out, "square.mp4")
    qwen3_vl_encode_video_file(clip, [moving_square(t) for t in 0:255]; fps=8)
    meta = qwen3_vl_probe_video_file(clip)
    meta.total_frames == 256 && meta.source_fps == 8 || error("unexpected clip")
    @info "Loading verified checkpoint" dtype
    data = verify_lengths(load_vl(model, dtype), clip)
    report = (; device=CUDA.name(CUDA.device()), julia=string(VERSION), cuda=string(pkgversion(CUDA)),
        dtype=label, source_frames=meta.total_frames, source_fps=meta.source_fps,
        file_sha256=_static_file_sha256(clip), model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"],
        script_sha256=_static_file_sha256(@__FILE__), data...)
    open(joinpath(out, "$label.json"), "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && verify_long_main(ARGS)
