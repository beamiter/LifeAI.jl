#!/usr/bin/env julia
# High-level acceptance of mixed vision and text dtypes, including single,
# multiple and moving images. References stay outside the generation calls.
include(joinpath(@__DIR__, "verify_qwen3_vl_batch_cuda.jl"))

function compare_precision_row(vectors, ids, oracle, expected)
    bytes2hex(sha256(oracle)) == expected || error("reference hash mismatch")
    ref = reshape(reinterpret(Float32, oracle), 151936, length(ids))
    all(isfinite, ref) || error("invalid reference")
    # Include the first differing decision. Later free generation uses a
    # different prefix, so its logits are not a like-for-like comparison.
    first_diff = findfirst(i -> ids[i] != argmax(view(ref, :, i)), eachindex(ids))
    n = something(first_diff, length(ids))
    diffs = [abs.(vectors[i] .- view(ref, :, i)) for i in 1:n]
    return (; first_diff, compared_steps=n,
        mean_abs=mean(sum(Float64, d) / length(d) for d in diffs),
        max_abs=maximum(maximum, diffs))
end

function check_fp32_vision(dir, precision_path, ch158, ch161, out)
    CUDA.functional() || error("CUDA required")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    m = load_vl(dir, BFloat16)
    vision = load_hf_qwen3_vl_vision_parameters(dir; target_dtype=Float32, to_device=CUDA.cu)
    eltype(vision.patch_weight) === Float32 && eltype(m.text.embedding) === BFloat16 ||
        error("unexpected parameters")
    options = (; allow_fp32_vision=true, stop_token_ids=Int[], capture_logits=true,
        processor_spec=m.processor_spec, video_processor_spec=m.video_processor_spec)
    shared = init_qwen3_vl_static_kv_cache(m.text; capacity=1468)
    pointers = pointer.(kv_tensors(shared))
    precision = JSON3.read(read(precision_path, String))
    cases = (("two_images", pair_chat()), ("video128", video_chat(joinpath(ch161,"square.mp4"),128)))
    teacher = JSON3.read(read(joinpath(ch161,"cuda","summary.json"), String))
    long = Dict{String, Any}()
    for (name, messages) in cases
        previous = only(filter(r -> r["name"] == name, teacher["results"]))
        ids = previous["generated_ids"]
        reference = read(joinpath(ch161, "cuda", "$name.f32"))
        observed = nothing
        for mode in (:dynamic, shared)
            GC.gc(true)
            CUDA.reclaim()
            r = generate_hf_qwen3_vl(vision, m.text, m.tokenizer, messages;
                options..., max_new_tokens=128, cache=mode)
            length(r.trace) == 128 && r.prompt_ids .- 1 == previous["prompt_ids"] ||
                error("input changed or short trace")
            all(l -> eltype(l.keys) === BFloat16 && eltype(l.values) === BFloat16, r.cache.layers) ||
                error("KV storage did not stay BF16")
            current = (; ids=r.generated_ids .- 1, position=r.cache.position,
                logits_sha256=array_digest(t.logits for t in r.trace), kv_sha256=kv_digest(r.cache))
            if mode === :dynamic
                observed = current
                name == "two_images" && current.logits_sha256 != precision["measurements"]["f32_bf16"]["logits_sha256"] &&
                    error("mixed high-level output differs from isolated diagnostic")
                old = compare_precision_row([t.logits for t in r.trace], r.generated_ids,
                    reference, previous["logits_sha256"])
                long[name] = (; observed..., compared_with_bf16=old)
            else
                current == observed || error("mixed dynamic and reused results differ")
                pointer.(kv_tensors(shared)) == pointers || error("static storage changed")
            end
        end
        println("verified ", name)
        flush(stdout)
    end
    chats = batch_chats()
    batch_cache = init_qwen3_vl_batch_static_kv_cache(m.text; capacity=157, batch_size=3)
    function batch(tower, mode)
        generate_hf_qwen3_vl_batch(tower, m.text, m.tokenizer, chats;
            options..., cache=mode, max_new_tokens=8)
    end
    original = batch(m.vision, :dynamic)
    dynamic = batch(vision, :dynamic)
    reused = batch(vision, batch_cache)
    for (a,b) in zip(dynamic.cache_layers, reused.cache_layers)
        array_digest((a.keys,a.values)) == array_digest((b.keys,b.values)) || error("batch KV mismatch")
    end
    hf = JSON3.read(read(joinpath(ch158,"reference","reference.json"), String))
    old = JSON3.read(read(joinpath(ch158,"after","batch","bfloat16","summary.json"),String))
    comparisons = map(eachindex(chats)) do i
        a,b,c = original.results[i],dynamic.results[i],reused.results[i]
        b.trace == c.trace && b.generated_ids == c.generated_ids || error("batch trace changed")
        ref = hf["results"][i]
        a.prompt_ids == b.prompt_ids && b.prompt_ids .- 1 == ref["prompt_ids"] || error("batch prompt differs")
        array_digest(t.logits for t in a.trace) == old["results"][i]["logits_sha256"] ||
            error("batch baseline changed")
        oracle = read(joinpath(ch158, "reference", "$i.f32"))
        evaluate(r) = compare_precision_row([t.logits for t in r.trace], r.generated_ids, oracle, ref["logits_sha256"])
        (; row=i, bf16=evaluate(a), mixed=evaluate(b), reference_sha256=ref["logits_sha256"],
            logits_sha256=array_digest(t.logits for t in b.trace))
    end
    report = (; long, comparisons, dynamic_reused_exact=true, kv_dtype="bfloat16",
        device=CUDA.name(CUDA.device()), script_sha256=_static_file_sha256(@__FILE__),
        model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"])
    open(out, "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 5 || error("usage: MODEL_DIR PRECISION_JSON CH158_DIR CH161_DIR OUT_JSON")
    check_fp32_vision(ARGS...)
end
