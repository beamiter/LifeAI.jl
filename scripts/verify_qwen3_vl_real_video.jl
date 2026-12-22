#!/usr/bin/env julia
# Real-video frame grounding. Ground truth is read only by the separate scorer.
include(joinpath(@__DIR__, "verify_qwen3_vl_long_video_cuda.jl"))

const REAL_FACE_PROMPT = "Locate the person's face in this image. Return one bounding box as JSON with a bbox_2d field, in normalized coordinates from 0 to 1000. Output only JSON."

function real_frames(dir, name, start)
    path = joinpath(dir, name, "$name.webm")
    full = qwen3_vl_decode_video_file(path; target_fps=25.0, frame_factor=1,
        min_frames=1, max_frames=1000)
    full.total_frames == length(full.frames) && full.frame_indices == collect(0:full.total_frames-1) ||
        error("clip must decode without subsampling")
    frames = (start - 1) .+ qwen3_vl_sample_frame_indices(full.total_frames - start + 1;
        source_fps=full.source_fps, min_frames=32, max_frames=32)
    return (; frames, images=full.frames[frames .+ 1], full.width, full.height, full.total_frames,
        full.source_fps, clip_sha256=_static_file_sha256(path))
end

function real_grounding(m, vision, shared, sample, precision, name, out, scale)
    records = NamedTuple[]
    mixed = precision == "mixed"
    for start in 1:4:length(sample.frames)
        ids = start:(start + 3)
        chats = map(ids) do i
            source = sample.images[i]
            image = scale == 1 ? source : repeat(source; inner=(scale, scale, 1))
            [(role="user", content=Any[
                (type="image", image), (type="text", text=REAL_FACE_PROMPT)])]
        end
        result = generate_hf_qwen3_vl_batch(vision, m.text, m.tokenizer, chats;
            allow_fp32_vision=mixed, cache=shared, max_new_tokens=64,
            processor_spec=m.processor_spec, video_processor_spec=m.video_processor_spec)
        for (i, row) in zip(ids, result.results)
            raw = row.completion
            box = try
                parse_qwen3_vl_grounding_box(raw)
            catch err
                err isa ArgumentError || rethrow()
                nothing
            end
            push!(records, (; frame=sample.frames[i], raw, box))
        end
        println((name, precision, last(ids), records[end].box))
        flush(stdout)
    end
    report = (; name, precision, scale, sample.clip_sha256, sample.source_fps, sample.total_frames,
        sample.width, sample.height, records, prompt=REAL_FACE_PROMPT, device=CUDA.name(CUDA.device()),
        model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"],
        script_sha256=_static_file_sha256(@__FILE__), julia=string(VERSION), cuda=string(pkgversion(CUDA)))
    open(joinpath(out, "$name-$precision.json"), "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
end

function verify_real_main(args)
    length(args) in (3, 4) || error("usage: MODEL_DIR DATA_DIR TRACE_DIR [1|2]")
    model, data, out = args[1:3]
    scale = length(args) == 4 ? parse(Int, args[4]) : 1
    scale in (1, 2) || error("scale must be 1 or 2")
    mkpath(out)
    CUDA.functional() || error("CUDA required")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(model, file)) == expected || error("unexpected $file")
    end
    m = load_vl(model, BFloat16)
    fp = load_hf_qwen3_vl_vision_parameters(model; target_dtype=Float32, to_device=CUDA.cu)
    shared = init_qwen3_vl_batch_static_kv_cache(m.text; capacity=512, batch_size=4)
    ptrs = pointer.(kv_tensors(shared))
    for (name, start) in (("faceocc2", 1), ("david", 300))
        sample = real_frames(data, name, start)
        for (precision, vision) in (("bf16", m.vision), ("mixed", fp))
            GC.gc(true)
            CUDA.reclaim()
            real_grounding(m, vision, shared, sample, precision, name, out, scale)
            ptrs == pointer.(kv_tensors(shared)) || error("cache allocation changed")
        end
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && verify_real_main(ARGS)
