# OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/qwen3_vl_prepared_media.jl
# Measure only the media side of an in-memory video question. Exclude frame
# creation, chat templating, tokenization, text decoding and device transfers.
module Qwen3VLPreparedMediaBenchmark
using LifeAI
using LinearAlgebra: BLAS
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "test", "support", "qwen3_vl_tiny_vision.jl"))

function media_features(vision, messages, spec, text)
    media = LifeAI._qwen3_vl_generation_media(messages)
    processed = LifeAI._qwen3_vl_generation_process_media(
        media, spec, spec; vision_parameters=vision)
    return LifeAI._qwen3_vl_chat_features(vision, processed, 1, text)
end

function measure(operation, reference)
    function check(result)
        features = result isa Qwen3VLPreparedMedia ? result.features : result
        @assert features.visual_embeddings == reference.visual_embeddings
        @assert features.deepstack == reference.deepstack
    end
    check(operation())
    GC.gc()
    samples = map(1:7) do _
        timed = @timed operation()
        check(timed.value)
        (; timed.time, timed.bytes)
    end
    return (; median_ms=1000 * median(s.time for s in samples),
            median_bytes=Int(median(s.bytes for s in samples)))
end

function run_benchmark()
    vision = _ch43_tiny_parameters(Float32)
    base = qwen3_vl_video_processor_spec()
    spec = Qwen3VLProcessorSpec(
        base.preprocessor_config_sha256, base.processor_class, base.image_processor_type,
        16, 16 * 16 * 16, vision.spec.patch_size, vision.spec.temporal_patch_size,
        vision.spec.spatial_merge_size, base.image_mean, base.image_std)
    rng = Xoshiro(169)
    frames = [rand(rng, UInt8, 16, 16, 3) for _ in 1:16]
    item = (type="video", video=frames, fps=2.0)
    prepare() = Qwen3VLPreparedMedia(vision, item; video_processor_spec=spec)
    saved = prepare()
    chat(video) = ((role="user", content=(video,)),)
    raw = chat(item)
    prepared = chat((type="video", video=saved))
    text = (; embedding=zeros(Float32, 1, 1)) # Only the embedding dtype is needed.
    reference = media_features(vision, raw, spec, text)
    @assert length(reference.deepstack) == 3
    @assert saved.grid == (8, 8, 8)
    # Count just the four cached matrices. Weights are held by reference.
    feature_bytes = sum(sizeof, (saved.features.visual_embeddings, saved.features.deepstack...))
    report = (; julia=VERSION, cpu=Sys.CPU_NAME, blas_threads=BLAS.get_num_threads(),
              frames=length(frames), frame_size=saved.original_size, samples=7,
              visual_tokens=size(saved.features.visual_embeddings, 2), feature_bytes,
              prepare_once=measure(prepare, reference),
              raw_request=measure(() -> media_features(vision, raw, spec, text), reference),
              prepared_request=measure(() -> media_features(vision, prepared, spec, text), reference))
    println(report)
    return report
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && Qwen3VLPreparedMediaBenchmark.run_benchmark()
