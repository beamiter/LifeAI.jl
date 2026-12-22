#!/usr/bin/env julia
include(joinpath(@__DIR__, "verify_qwen3_vl_long_video_cuda.jl"))

function batch_chats()
    frames = [moving_square(t) for t in (0, 24, 48, 72)]
    video = (type="video", video=frames, fps=2.0)
    chat(items...) = [(role="user", content=Any[items...])]
    return [
        chat((type="image", image=moving_square(12)),
            (type="text", text="What color is the square?")),
        chat(video, (type="text", text="Describe this video.")),
        chat((type="image", image=moving_square(76)), video,
            (type="text", text="What shape appears in both?")),
    ]
end

function verify_batch(model, out, dtype)
    chats = batch_chats()
    n = 8
    function generate(items; pad_token_id=1, stop_token_ids=Int[])
        generate_hf_qwen3_vl_batch(model.vision, model.text, model.tokenizer, items;
            pad_token_id, max_new_tokens=n, stop_token_ids, capture_logits=true,
            processor_spec=model.processor_spec, video_processor_spec=model.video_processor_spec)
    end
    batch = generate(chats)
    length(unique(batch.prompt_lengths)) == length(chats) || error("missing padding")
    width = maximum(batch.prompt_lengths)
    size(batch.cache_mask) == (width + n - 1, 3) || error("wrong cache mask")
    for layer in batch.cache_layers, a in (layer.keys, layer.values)
        size(a)[3:4] == size(batch.cache_mask) || error("wrong cache geometry")
        eltype(a) === dtype || error("wrong cache dtype")
    end

    # Check padding invariance at fixed shape, then change physical column order.
    repadded = generate(chats; pad_token_id=2)
    reordered = generate(reverse(chats))
    results = map(eachindex(chats)) do i
        actual = batch.results[i]
        single = run_vl(model, chats[i], :dynamic, n)
        other = reordered.results[end + 1 - i]
        actual.prompt_ids == single.prompt_ids == other.prompt_ids || error("prompt mismatch")
        count(batch.cache_mask[:, i]) == length(single.prompt_ids) + n - 1 ||
            error("unexpected number of valid keys")
        length(actual.generated_ids) == n || error("short result")
        all(s -> s.logits == repadded.results[i].trace[s.step].logits, actual.trace) ||
            error("filler affects output")
        actual.generated_ids == other.generated_ids || error("batch order changes greedy tokens")
        order_diff = maximum(maximum(abs, a.logits .- b.logits) for (a,b) in zip(actual.trace, other.trace))
        order_diff <= (dtype === Float32 ? 2f-4 : 0.125f0) || error("batch order changes logits")
        mismatch = findfirst(actual.generated_ids .!= single.generated_ids)
        # Only compare distributions conditioned on the same preceding tokens.
        common = something(mismatch, n)
        diffs = [maximum(abs, actual.trace[s].logits .- single.trace[s].logits) for s in 1:common]
        all(isfinite, diffs) || error("non-finite logits")
        if dtype === Float32
            isnothing(mismatch) || error("Float32 greedy mismatch for row $i")
            maximum(diffs) <= 2f-4 || error("Float32 discrepancy for row $i")
        end
        logits_digest = array_digest(s.logits for s in actual.trace)
        open(joinpath(out, "$i.f32"), "w") do io
            for step in actual.trace
                write(io, step.logits)
            end
        end
        @info "Verified row" i actual.completion mismatch diffs
        (; prompt_ids=actual.prompt_ids .- 1, generated_ids=actual.generated_ids .- 1,
           single_ids=single.generated_ids .- 1, actual.completion, logits_sha256=logits_digest,
           first_difference=mismatch, same_prefix_max_abs=diffs, reordered_max_abs=order_diff)
    end
    eos = first(batch.results[1].generated_ids)
    early = generate(chats; stop_token_ids=[eos])
    counts = [length(r.generated_ids) for r in early.results]
    counts[1] == 1 && maximum(counts) > 1 || error("expected independent stopping")
    for (i, result) in enumerate(early.results)
        baseline = batch.results[i].generated_ids
        last = findfirst(==(eos), baseline)
        result.generated_ids == baseline[1:something(last, n)] || error("early stop changed neighbors")
        result.stop_reason == (isnothing(last) ? :length : :eos) || error("wrong stop reason")
        count(early.cache_mask[:, i]) == batch.prompt_lengths[i] + counts[i] - 1 ||
            error("finished row added keys")
    end
    (; results, batch.prompt_lengths, early_stop_lengths=counts, pad_invariant=true,
       cache_shape=collect(size(batch.cache_layers[1].keys)), token_id_base=0)
end

function verify_batch_main(args)
    length(args) == 3 || error("usage: MODEL_DIR OUTPUT_DIR float32|bfloat16")
    dir, out, label = args
    dtype = Dict("float32"=>Float32, "bfloat16"=>BFloat16)[label]
    CUDA.functional() || error("CUDA is required")
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    dest = joinpath(out, label)
    mkpath(dest)
    report = verify_batch(load_vl(dir, dtype), dest, dtype)
    open(joinpath(dest, "summary.json"), "w") do io
        JSON3.pretty(io, (; device=CUDA.name(CUDA.device()), julia=string(VERSION),
            cuda=string(pkgversion(CUDA)), dtype=label, script_sha256=_static_file_sha256(@__FILE__),
            model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"], report...))
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && verify_batch_main(ARGS)
