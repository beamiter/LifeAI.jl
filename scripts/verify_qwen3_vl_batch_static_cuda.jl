#!/usr/bin/env julia
# Chapters 159–160, 168–169 and 190. Reuse Chapter 158 inputs, checkpoint checks and CUDA loader.
include(joinpath(@__DIR__, "verify_qwen3_vl_batch_cuda.jl"))
using Random: MersenneTwister

function run_batch_case(m, chats, cache, steps; capture_logits=true, stop_token_ids=Int[], kwargs...)
    generate_hf_qwen3_vl_batch(m.vision, m.text, m.tokenizer, chats;
        cache, max_new_tokens=steps, capture_logits, stop_token_ids,
        processor_spec=m.processor_spec, video_processor_spec=m.video_processor_spec, kwargs...)
end

# Reconstruct the top-k / nucleus support independently. Rank by score then
# token ID, and perform inverse CDF sampling in vocabulary order.
function check_sample(step, draw)
    values = step.logits ./ step.temperature
    ranked = sortperm(values; rev=true, alg=Base.Sort.MergeSort)[1:step.top_k]
    mass = exp.(Float64.(values[ranked]) .- maximum(values))
    cutoff = findfirst(>=(Float64(step.top_p) * sum(mass)), cumsum(mass))
    ids = sort(ranked[1:cutoff])
    prob = exp.(Float64.(values[ids]) .- maximum(values))
    prob ./= sum(prob)
    dist = step.distribution
    ids == dist.token_ids && values[ids] == dist.logits || error("filter mismatch")
    isapprox(prob, dist.probabilities; rtol=2e-6, atol=2e-7) || error("probability mismatch")
    selected = findfirst(>(draw), cumsum(prob))
    step.sample_uniform === draw && ids[selected] == step.token_id || error("draw mismatch")
    step.sampled_probability == dist.probabilities[selected] || error("trace mismatch")
    return maximum(abs, prob .- dist.probabilities)
end

function batch_signature(batch)
    for (col, result) in enumerate(batch.results)
        valid = isempty(result.generated_ids) ? 0 :
            length(result.prompt_ids) + length(result.generated_ids) - 1
        count(batch.cache_mask[:, col]) == valid ||
            error("invalid key mask")
    end
    all(size(t)[3:4] == size(batch.cache_mask)
        for layer in batch.cache_layers for t in (layer.keys, layer.values)) ||
        error("invalid logical KV prefix")
    # Include padded and finished positions as well as live keys and values.
    kv = array_digest(t for l in batch.cache_layers for t in (l.keys, l.values))
    logits = [array_digest(s.logits for s in r.trace) for r in batch.results]
    return (; logits, kv, ids=[r.generated_ids .- 1 for r in batch.results],
        lengths=batch.prompt_lengths, position=size(batch.cache_mask, 1))
end

function compare_case(model, chats, shared, name, steps; kwargs...)
    dynamic = run_batch_case(model, chats, :dynamic, steps; kwargs...)
    signature = batch_signature(dynamic)
    for cache in (:static, shared)
        result = run_batch_case(model, chats, cache, steps; kwargs...)
        result.cache_mask == dynamic.cache_mask || error("$name: different cache masks")
        result.attention_mask == dynamic.attention_mask || error("$name: different prompt masks")
        for (r, d) in zip(result.results, dynamic.results)
            r.strategy === d.strategy && r.prompt_ids == d.prompt_ids && r.generated_ids == d.generated_ids &&
                r.stop_reason == d.stop_reason && r.completion == d.completion &&
                isequal(r.trace, d.trace) || error("$name: different output or trace")
        end
        batch_signature(result) == signature || error("$name: logits or KV bits differ")
        result.cache.position == signature.position || error("wrong cache position")
        result.cache.active_batch_size == length(chats) || error("wrong active column count")
        if cache === :static
            budget = steps isa Integer ? steps : maximum(steps)
            result.cache.capacity == maximum(signature.lengths) + max(0, budget - 1) ||
                error("unexpected inferred capacity")
        else
            result.cache === shared || error("cache replaced")
        end
    end
    @info "Matched dynamic, fresh and reused" name signature.position
    flush(stderr)
    return signature, dynamic.results
end

function check_prepared_video(model, chats, cache, one, raw_rows)
    # The last two fixture chats share one video. Its timing is already
    # encoded in the saved object, so do not forward the original fps field.
    video = first(only(chats[1]).content)
    saved = Qwen3VLPreparedMedia(model.vision, video;
        video_processor_spec=model.video_processor_spec)
    prepared = map(chats) do chat
        message = only(chat)
        content = Any[item.type == "video" ? (type="video", video=saved) : item
                      for item in message.content]
        [merge(message, (; content))]
    end
    # A single video gives identical vision GEMM shapes for the two paths.
    replay = run_batch_case(model, prepared[1:1], cache, length(only(one.ids)))
    replay.cache === cache && cache.position == one.position && cache.active_batch_size == 1 &&
        batch_signature(replay) == one ||
        error("prepared video changed the raw single-video result or cache")
    # Only the raw image enters the tower here. Compare bits within these
    # cache modes, and check input geometry against both original prompts.
    mixed, rows = compare_case(model, prepared, cache, "raw image and prepared video", 2)
    function check_inputs(r, raw)
        r.prompt_ids == raw.prompt_ids && r.video_timestamps == raw.video_timestamps &&
            r.video_grid_thw == raw.video_grid_thw && r.image_grid_thw == raw.image_grid_thw ||
            error("preparing the video changed the input")
    end
    check_inputs(only(replay.results), first(raw_rows))
    foreach(check_inputs, rows, raw_rows)
    return (; single_video_exact=true, mixed)
end

function measured_case(model, chats, cache, expected)
    GC.gc(true)
    CUDA.synchronize()
    timed = CUDA.@timed run_batch_case(model, chats, cache, 32; capture_logits=false)
    [r.generated_ids .- 1 for r in timed.value.results] == expected || error("timed IDs changed")
    return (; seconds=timed.time, gpu_bytes=timed.gpu_bytes)
end

function check_batch_storage(model, previous)
    chats = batch_chats()
    cache = init_qwen3_vl_batch_static_kv_cache(model.text; capacity=157, batch_size=3)
    storage = kv_tensors(cache)
    ptrs = pointer.(storage)
    length(unique(ptrs)) == 56 || error("aliased K/V storage")
    function check_storage()
        all(kv_tensors(cache) .=== storage) && pointer.(kv_tensors(cache)) == ptrs ||
            error("KV storage changed")
    end
    greedy, rows = compare_case(model, chats, cache, "greedy", 8)
    for (i, row) in enumerate(previous["results"])
        greedy.logits[i] == row["logits_sha256"] && greedy.ids[i] == row["generated_ids"] ||
            error("Chapter 158 trace changed at row $i")
    end
    check_storage()
    # Unequal budgets must preserve each active prefix and the padded width.
    budgets = [1, 3, 8]
    limited, lr = compare_case(model, chats, cache, "per-chat limits", budgets)
    for (r, full, n) in zip(lr, rows, budgets)
        r.generated_ids == first(full.generated_ids, n) && isequal(r.trace, full.trace[1:n]) ||
            error("a neighboring limit changed the greedy prefix")
    end
    check_storage()
    small, small_rows = compare_case(model, chats[2:3], cache, "two rows", 4)
    check_storage()
    one, _ = compare_case(model, chats[2:2], cache, "one row", 6)
    check_storage()
    prepared = check_prepared_video(model, chats[2:3], cache, one, small_rows)
    check_storage()
    early, _ = compare_case(model, chats, cache, "early EOS", 8;
        stop_token_ids=[rows[1].generated_ids[1]])
    length.(early.ids) == [1, 8, 8] && early.ids[2:3] == greedy.ids[2:3] ||
        error("early stop changed another row")
    check_storage()
    # All first tokens would stop under the shared policy. Inherit it in
    # column one, replace it in column two and disable it in column three.
    independent, ir = compare_case(model, chats, cache, "independent stop IDs", 3;
        stop_token_ids=[first(r.generated_ids) for r in rows],
        stop_token_ids_by_request=[nothing, [rows[2].generated_ids[2]], Int[]])
    for (r, full, n) in zip(ir, rows, 1:3)
        r.stop_reason === (n == 3 ? :length : :eos) &&
            isequal(r.trace, full.trace[1:n]) || error("wrong per-chat stop or prefix")
    end
    check_storage()
    draws = rand(MersenneTwister(160), Float64, 8, 3)
    sampled, sr = compare_case(model, chats, cache, "sampling", 8; strategy=:sample,
        temperature=0.85f0, top_k=32, top_p=0.92f0, capture_distribution=true, sample_uniforms=draws)
    check_storage()
    errors = [check_sample(sr[b].trace[s], draws[s,b]) for s in 1:8, b in 1:3]
    sampled.ids != greedy.ids || error("sampled fixture did not exercise a different path")
    # End the greedy column on its first callback, change the second column's
    # filters and require the third column to match the all-sampled run.
    mixed, mixed_rows = compare_case(model, chats, cache, "mixed strategies", 8;
        strategy=:sample, temperature=0.85f0, top_k=32, top_p=0.92f0,
        sampling_by_request=[(; strategy=:greedy), (; top_k=8, temperature=0.6f0), nothing],
        sample_uniforms=draws, capture_distribution=true,
        on_token=(b, id) -> b == 1 ? :stop : nothing)
    mixed_rows[1].stop_reason === :callback && mixed_rows[1].trace == rows[1].trace[1:1] ||
        error("wrong callback or greedy prefix")
    mixed_rows[3].trace == sr[3].trace || error("mixed batch changed the shared sampling trace")
    for t in mixed_rows[2].trace
        (t.top_k, t.temperature, t.top_p) == (8, 0.6f0, 0.92f0) || error("wrong sampling filters")
        check_sample(t, draws[t.step, 2])
    end
    check_storage()
    # Skipping the middle video changes the vision batch geometry. Compare
    # like-for-like cache modes and independently check the surviving draws.
    masked_budgets = [2, 0, 8]
    masked, mr = compare_case(model, chats, cache, "zero-budget sampling", masked_budgets;
        strategy=:sample, temperature=0.85f0, top_k=32, top_p=0.92f0,
        capture_distribution=true, sample_uniforms=draws)
    length.(masked.ids) == masked_budgets || error("invalid per-chat generation lengths")
    masked.lengths == greedy.lengths || error("zero budget changed prompt lengths")
    masked_errors = [check_sample(entry, draws[step, b])
        for (b, r) in enumerate(mr) for (step, entry) in enumerate(r.trace)]
    check_storage()
    long, _ = compare_case(model, chats, cache, "exact capacity", 32)
    check_storage()
    long.position == cache.capacity || error("expected a full cache")
    for (steps, invalid) in (
        (33, (;)),
        (8, (; strategy=:sample, sample_uniforms=fill(NaN, 8, 3))),
        (8, (; stop_token_ids_by_request=[nothing, Int[], [0]])),
        (8, (; sampling_by_request=[nothing, nothing, (; strategy=:sample, top_k=0)])),
        (8, (; on_token=id -> nothing)),
    )
        try
            run_batch_case(model, chats, cache, steps; invalid...)
            error("expected preflight rejection")
        catch err
            err isa ArgumentError || rethrow()
        end
        cache.position == 157 && cache.active_batch_size == 3 &&
            array_digest(storage) == long.kv || error("rejection modified the previous request")
    end
    # Warm up the no-trace calls. Exclude GC and initial cache allocation.
    for mode in (:dynamic, cache)
        measured_case(model, chats, mode, long.ids)
    end
    pairs = map(1:4) do i
        a, b = isodd(i) ? (:dynamic, cache) : (cache, :dynamic)
        x = measured_case(model, chats, a, long.ids)
        y = measured_case(model, chats, b, long.ids)
        isodd(i) ? (; dynamic=x, reused=y) : (; dynamic=y, reused=x)
    end
    check_storage()
    reset_qwen3_vl_static_kv_cache!(cache; clear=true)
    all(a -> all(iszero, a), storage) && isempty(cache) || error("clear failed")
    check_storage()
    return (; greedy, limited, budgets, small, one, prepared, early, independent,
        sampled, mixed, masked, masked_budgets, long,
        sample_uniforms_by_row=[draws[:,b] for b in axes(draws, 2)],
        sample_probability_max_abs=maximum(errors), sampled_decisions=length(errors),
        masked_probability_max_abs=maximum(masked_errors), masked_decisions=length(masked_errors),
        exact_traces_and_kv=true, capacity=cache.capacity, kv_buffers=length(ptrs),
        storage_bytes=sum(sizeof, storage), reset_clear=true, rejection_preserved_cache=true,
        pairs)
end

function static_batch_main(args)
    length(args) == 3 || error("usage: MODEL_DIR OUTPUT_DIR float32|bfloat16")
    dir, out, label = args
    dtype = Dict("float32"=>Float32, "bfloat16"=>BFloat16)[label]
    CUDA.functional() || error("CUDA is required")
    CUDA.allowscalar(false)
    for (file, expected) in _STATIC_EXPECTED_ASSET_SHA256
        _static_file_sha256(joinpath(dir, file)) == expected || error("unexpected $file")
    end
    history = joinpath(@__DIR__, "..", "benchmark_results", "qwen3_vl_batch", "summary.json")
    previous = only(filter(r -> r["dtype"] == label, JSON3.read(read(history, String))["cuda"]))
    model = load_vl(dir, dtype)
    summary = check_batch_storage(model, previous)
    mkpath(out)
    open(joinpath(out, "$label.json"), "w") do io
        JSON3.pretty(io, (; device=CUDA.name(CUDA.device()), julia=string(VERSION),
            cuda=string(pkgversion(CUDA)), dtype=label, token_id_base=0,
            verifier_sha256=_static_file_sha256(@__FILE__),
            chapter158_sha256=_static_file_sha256(history),
            model_sha256=_STATIC_EXPECTED_ASSET_SHA256["model.safetensors"], summary...))
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && static_batch_main(ARGS)
