#!/usr/bin/env julia
# Chapter 164. Replay the frozen CUDA prefix using the production dynamic
# decoder blocks. Reference tensors are for counterfactual probes only.
if !isdefined(@__MODULE__, :load_vl)
    include(joinpath(@__DIR__, "verify_qwen3_vl_long_video_cuda.jl"))
end

function split_reference(ch161, root)
    meta = JSON3.read(read(joinpath(root, "metadata.json"), String))
    meta["source_logits_bitwise_exact"] && meta["decisions"] == 128 || error("bad oracle")
    meta["teacher_summary_sha256"] == _static_file_sha256(joinpath(ch161, "cuda", "summary.json")) ||
        error("teacher digest mismatch")
    meta["reference_sha256"] == _static_file_sha256(joinpath(ch161, "reference", "reference.json")) ||
        error("reference digest mismatch")
    ref = Dict{String,Array{Float32}}()
    for (key, entry) in pairs(meta["files"])
        name = String(key)
        path = joinpath(root, "$name.f32")
        _static_file_sha256(path) == entry["sha256"] || error("changed $name")
        shape = Tuple(reverse(Int.(entry["shape"])))
        ref[name] = reshape(copy(reinterpret(Float32, read(path))), shape)
        all(isfinite, ref[name]) || error("nonfinite $name")
    end
    return meta, ref
end

split_host(t) = Array(Float32.(t))
split_bf(t) = BFloat16.(CuArray(t))

function split_metric(a, b)
    x, y = vec(split_host(a)), vec(b)
    length(x) == length(y) || error("tensor shape mismatch")
    delta = abs.(x .- y)
    (; count=length(y), unequal=count(!iszero, delta), max_abs=maximum(delta),
        mean_abs=sum(Float64, delta)/length(delta), relative_l2=norm(delta)/max(norm(y), eps(Float32)))
end

function split_vision(m, request, ref)
    v = m.vision
    grid = request.processed.grid_thw
    pixels = split_bf(request.processed.pixel_values)
    input = Qwen3VLVisionInput(pixels, grid; spec=v.spec)
    f = hf_qwen3_vl_vision_forward(v, input; capture_layers=(0, 23))
    patch = LifeAI._qwen3_vl_linear(v.patch_weight, v.patch_bias, pixels)
    pos = LifeAI._qwen3_vl_interpolated_positions(v.spec, v.pos_embedding, grid)
    x = BFloat16.(Float32.(patch) .+ Float32.(pos))
    c, s, ranges = LifeAI._qwen3_vl_vision_rope(v.spec, x, grid)
    b = v.blocks[1]
    normed = LifeAI._qwen3_vl_layernorm(x, b.norm1.scale, b.norm1.bias)
    qkv = LifeAI._qwen3_vl_linear(b.qkv_weight, b.qkv_bias, normed)
    att = LifeAI._qwen3_vl_vision_attention(v.spec, b, normed, c, s, ranges)
    nodes = ("pixels"=>pixels, "patch"=>patch, "vision_input"=>x,
        "vision_cos"=>c, "vision_sin"=>s, "norm1"=>normed, "qkv"=>qkv,
        "attention"=>att, "vision_0"=>f.checkpoints[0], "vision_23"=>f.checkpoints[23],
        "visual"=>f.visual_embeddings, ("deep_$(i-1)"=>f.deepstack[i] for i in 1:3)...)
    metrics = Dict(name=>split_metric(value, ref[name]) for (name, value) in nodes)
    # Feed the reference layer input through each operation separately.
    metrics["norm1_same_input"] = split_metric(LifeAI._qwen3_vl_layernorm(
        split_bf(ref["vision_input"]), b.norm1.scale, b.norm1.bias), ref["norm1"])
    metrics["qkv_same_input"] = split_metric(LifeAI._qwen3_vl_linear(
        b.qkv_weight, b.qkv_bias, split_bf(ref["norm1"])), ref["qkv"])
    return (; visual_embeddings=f.visual_embeddings, deepstack=f.deepstack), metrics
end

function split_decode(text, token, cache, layer_inputs)
    spec = text.spec
    x = reshape(LifeAI.gather(text.embedding, reshape([token], 1, 1)), :, 1, 1)
    pos = fill(cache.position + cache.rope_delta, 3, 1, 1)
    c, s = LifeAI._qwen3_vl_text_mrope(spec, text.embedding, pos)
    layers = Vector{Any}(undef, length(cache.layers))
    for i in eachindex(layers)
        layer_inputs === nothing || push!(layer_inputs, vec(split_host(x)))
        x, layers[i] = LifeAI._qwen3_vl_cache_block(
            spec, text.blocks[i], x, c, s, nothing, cache.layers[i])
    end
    hidden = LifeAI._qwen3_vl_text_rmsnorm(x, text.final_norm, spec.rms_norm_eps)
    updated = Qwen3VLKVCache(Tuple(layers), cache.position + 1, cache.rope_delta, 1)
    return hidden, updated
end

function split_replay(text, req, features, ids)
    p, cache = hf_qwen3_vl_text_prefill_cached(text, req.prompt_ids, req.rope_layout;
        vision_features=features, cache=init_qwen3_vl_kv_cache(text))
    inputs = Vector{Float32}[]
    finals = Matrix{Float32}(undef, text.spec.hidden_size, length(ids))
    finals[:, 1] .= vec(split_host(p.final_hidden[:, end, :]))
    scores = Matrix{Float32}(undef, text.spec.vocab_size, length(ids))
    scores[:, 1] .= vec(split_host(p.logits))
    for i in 2:length(ids)
        hidden, cache = split_decode(text, ids[i-1] + 1, cache, i == 38 ? inputs : nothing)
        finals[:, i] .= vec(split_host(hidden))
        scores[:, i] .= vec(split_host(LifeAI._qwen3_vl_project_tied(text.embedding, hidden)))
    end
    return scores, finals, inputs
end

function split_summary(scores, reference, hf_ids)
    chosen = [argmax(v) - 1 for v in eachcol(scores)]
    (; disagreement_steps=findall(chosen .!= hf_ids), metrics=split_metric(scores, reference),
       logits_sha256=array_digest((scores,)), step38_id=chosen[38], step121_id=chosen[121])
end

function split_diagnosis(m, ch161, root, out)
    meta, ref = split_reference(ch161, root)
    meta["model_sha256"] == _STATIC_EXPECTED_ASSET_SHA256["model.safetensors"] ||
        error("unexpected checkpoint")
    ids = collect(Int, meta["conditioning_ids"])
    req = LifeAI._qwen3_vl_prepare_chat(m.text, m.tokenizer, pair_chat(), length(ids);
        processor_spec=m.processor_spec, video_processor_spec=m.video_processor_spec,
        tools=nothing, add_vision_id=false)
    req.prompt_ids .- 1 == meta["prompt_ids"] || error("different prompts")
    features, vision = split_vision(m, req, ref)
    path = joinpath(ch161, "reference", "two_images.f32")
    _static_file_sha256(path) == meta["reference_logits_sha256"] || error("changed HF reference")
    reference = reshape(copy(reinterpret(Float32, read(path))), :, length(ids))
    hf_ids = [argmax(col)-1 for col in eachcol(reference)]
    hf_visual = split_bf(ref["visual"])
    hf_deep = ntuple(i -> split_bf(ref["deep_$(i-1)"]), 3)
    variants = ("native"=>features,
        "hf_main"=>(; visual_embeddings=hf_visual, deepstack=features.deepstack),
        "hf_deep"=>(; visual_embeddings=features.visual_embeddings, deepstack=hf_deep),
        "hf_both"=>(; visual_embeddings=hf_visual, deepstack=hf_deep))
    trials = Dict{String,Any}()
    for (name, inputs) in variants
        scores, finals, entry = split_replay(m.text, req, inputs, ids)
        summary = split_summary(scores, reference, hf_ids)
        if name == "native"
            summary.logits_sha256 == _static_file_sha256(joinpath(ch161, "cuda", "two_images.f32")) ||
                error("native replay differs from Chapter 161")
        end
        # Recompute only the two competing vocabulary columns in Float64.
        # This isolates rounding at the output without changing any decision.
        competing = map((38, 121)) do step
            candidates = [ids[step], hf_ids[step]]
            weights = hcat([vec(split_host(m.text.embedding[:, id+1])) for id in candidates]...)
            project(h) = transpose(Float64.(weights)) * Float64.(h[:, step])
            (; step, candidates, unrounded=project(finals), rounded=scores[candidates .+ 1, step],
               reference_unrounded=project(ref["final"]), reference_rounded=reference[candidates .+ 1, step])
        end
        layers = [split_metric(tensor, ref["text_$(i-1)"]) for (i,tensor) in enumerate(entry)]
        trials[name] = (; summary..., competing, layers, final=split_metric(finals, ref["final"]))
        println((name, summary.disagreement_steps, competing))
        flush(stdout)
        GC.gc(true)
        CUDA.reclaim()
    end
    # Same hidden state and weights, same one-token projection geometry.
    projected = similar(reference)
    for t in eachindex(ids)
        h = reshape(split_bf(ref["final"][:, t]), :, 1, 1)
        projected[:, t] .= vec(split_host(LifeAI._qwen3_vl_project_tied(m.text.embedding, h)))
    end
    trials["hf_final"] = split_summary(projected, reference, hf_ids)
    report = (; julia=string(VERSION), cuda=string(pkgversion(CUDA)), device=CUDA.name(CUDA.device()),
        model_sha256=meta["model_sha256"], exporter_sha256=meta["script_sha256"],
        script_sha256=_static_file_sha256(@__FILE__), metadata_sha256=_static_file_sha256(joinpath(root,"metadata.json")),
        dtype="bfloat16", steps=length(ids), layer_input_step=38, token_id_base=0, vision, trials)
    open(out, "w") do io
        JSON3.pretty(io,report)
        println(io)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 4 || error("usage: MODEL_DIR CH161_DIR PROBE_DIR OUT_JSON")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(ARGS[1], file)) == expected || error("unexpected $file")
    end
    split_diagnosis(load_vl(ARGS[1], BFloat16), ARGS[2:end]...)
end
