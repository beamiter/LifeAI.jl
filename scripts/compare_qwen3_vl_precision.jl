#!/usr/bin/env julia
# Use a common fixed prefix and a separate CPU Float32 oracle. No reference
# hidden states enter these four Julia vision/decoder runs.
if !isdefined(@__MODULE__, :split_replay)
    include(joinpath(@__DIR__, "diagnose_qwen3_vl_bf16_split.jl"))
end

function precision_controls(bf, fp, chapter, ctrl, out)
    source = joinpath(chapter, "cuda", "summary.json")
    teacher = JSON3.read(read(source, String))
    meta = JSON3.read(read(joinpath(ctrl, "float32.json"), String))
    reference = joinpath(ctrl, "float32.f32")
    meta["teacher_summary_sha256"] == _static_file_sha256(source) || error("teacher mismatch")
    meta["logits_sha256"] == _static_file_sha256(reference) || error("FP32 trace mismatch")
    meta["model_sha256"] == _STATIC_EXPECTED_ASSET_SHA256["model.safetensors"] ||
        error("wrong reference checkpoint")
    row = only(filter(r -> r["name"] == "two_images", teacher["results"]))
    ids = collect(Int, row["generated_ids"])
    ids == meta["conditioning_ids"] || error("different prefixes")
    req = LifeAI._qwen3_vl_prepare_chat(bf.text, bf.tokenizer, pair_chat(), length(ids);
        processor_spec=bf.processor_spec, video_processor_spec=bf.video_processor_spec,
        tools=nothing, add_vision_id=false)
    req.prompt_ids .- 1 == row["prompt_ids"] || error("prompt mismatch")
    refs = reshape(copy(reinterpret(Float32, read(reference))), 151936, length(ids))
    oracle_ids = [argmax(c)-1 for c in eachcol(refs)]
    measurements = Dict{String,Any}()
    for (vname, vision) in (("bf16", bf.vision), ("f32", fp.vision))
        features = LifeAI._qwen3_vl_generation_vision_features(vision, req.processed, length(ids))
        for (tname, text) in (("bf16", bf.text), ("f32", fp.text))
            T = eltype(text.embedding)
            converted = (; visual_embeddings=T.(features.visual_embeddings),
                deepstack=map(f -> T.(f), features.deepstack))
            scores, _, _ = split_replay(text, req, converted, ids)
            summary = split_summary(scores, refs, oracle_ids)
            name = vname * "_" * tname
            if name == "bf16_bf16"
                summary.logits_sha256 == row["logits_sha256"] || error("BF16 baseline changed")
            end
            if name == "f32_f32"
                # Input and output must stay at Float32 across the full run.
                eltype(features.visual_embeddings) == T == Float32 || error("invalid Float32 control")
            end
            selections = map((38, 121)) do step
                candidates = step == 38 ? [4707, 8706] : [9124, 2168]
                (; step, candidates, logits=scores[candidates .+ 1, step],
                   reference=refs[candidates .+ 1, step], top=argmax(scores[:,step])-1,
                   reference_top=oracle_ids[step])
            end
            measurements[name] = (; summary..., selections)
            println((name, summary, selections))
            flush(stdout)
            GC.gc(true)
            CUDA.reclaim()
        end
    end
    open(out, "w") do io
        JSON3.pretty(io, (; reference=meta, script_sha256=_static_file_sha256(@__FILE__),
            source_sha256=_static_file_sha256(joinpath(@__DIR__, "diagnose_qwen3_vl_bf16_split.jl")),
            token_id_base=0, steps=length(ids), measurements))
        println(io)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 4 || error("usage: MODEL_DIR CH161_DIR CONTROL_DIR OUTPUT_JSON")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(ARGS[1], file)) == expected || error("unexpected $file")
    end
    precision_controls(load_vl(ARGS[1], BFloat16), load_vl(ARGS[1], Float32), ARGS[2:end]...)
end
