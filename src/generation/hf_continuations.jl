function _hf_continuation_ids(value, vocab_size, tokenizer)
    if value isa AbstractString
        tokenizer === nothing && throw(ArgumentError(
            "string candidates require a tokenizer"))
        value = encode(tokenizer, value; add_special_tokens=false)
    end
    value isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "each candidate must be text or a vector or tuple of token IDs"))
    _sampling_length(value, "continuation")
    return Int[_hf_control_token_id(id, vocab_size, "continuation token ID") for id in value]
end

function _hf_check_ranking(ranking)
    ranking === :sum || ranking === :mean || throw(ArgumentError(
        "ranking must be :sum or :mean"))
end

function _hf_prepare_continuations(candidates, vocab_size; tokenizer=nothing, ranking=:sum)
    _hf_check_ranking(ranking)
    candidates isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "candidates must be a nonempty vector or tuple of continuations"))
    _sampling_length(candidates, "candidates")
    paths = sizehint!(Vector{Int}[], length(candidates))
    total = 0
    for candidate in candidates
        ids = _hf_continuation_ids(candidate, vocab_size, tokenizer)
        total += length(ids)
        total <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
            "candidates exceed the total limit of $MAX_SAMPLING_VOCAB_SIZE IDs"))
        push!(paths, ids)
    end
    return (; paths, longest=maximum(length, paths), ranking, vocab_size)
end

# Lexicographic sorting makes all continuations of one prefix contiguous.
# Score every outgoing edge before advancing the cache. Only sibling ranges
# and their parent states need to survive, never full vocabulary logits.
function _hf_score_prefix!(pending, scores, paths, order, lo, hi, depth, context)
    start = largest = length(pending) + 1
    while hi >= lo
        id = paths[order[hi]][depth]
        value = _hf_token_logprob(context, id)
        last = hi
        while hi >= lo && paths[order[hi]][depth] == id
            scores[order[hi]][depth] = value
            hi -= 1
        end
        # Shorter labels (including duplicates) sort before their extensions.
        first = hi + 1
        while first <= last && length(paths[order[first]]) == depth
            first += 1
        end
        if first <= last
            group = first:last
            push!(pending, group)
            length(group) > length(pending[largest]) && (largest = length(pending))
        end
    end
    # Visit the largest group last, after releasing the parent. Each
    # group visited while retaining a parent has at most half as many
    # candidates, bounding the number of live ancestor caches logarithmically.
    if largest != start
        pending[start], pending[largest] = pending[largest], pending[start]
    end
    return nothing
end

function _hf_scoring_limit(value)
    limit = _strict_host_int(value, "max_candidate_tokens")
    1 <= limit <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
        "max_candidate_tokens must be in 1:$MAX_SAMPLING_VOCAB_SIZE"))
    return limit
end

function _hf_scoring_cache(cache)
    cache === :dynamic || cache === :static || throw(ArgumentError(
        "cache must be :dynamic or :static"))
    return cache
end

function _hf_scoring_column(logits, host, vocab_size)
    raw = _hf_generation_last_logits(logits, host)
    length(raw) == vocab_size || throw(DimensionMismatch(
        "continuation logits do not match the model vocabulary"))
    return raw
end

function _hf_score_continuations(decode, prompt_ids, prepared, logits, state)
    raw = _hf_scoring_column(logits, cpu_device(), prepared.vocab_size)
    return _hf_score_from_context(decode, prompt_ids, prepared, _hf_logprob_context(raw), state)
end

function _hf_score_result(prompt_ids, results, ranking, decode_steps)
    field = ranking === :sum ? :logprob : :mean_logprob
    best_index = argmax(i -> getproperty(results[i], field), eachindex(results))
    return (; prompt_ids, results, best_index, ranking, decode_steps)
end

# Single-token labels all read the prompt's final distribution. No ordering
# or traversal is needed, and each duplicate still owns its result arrays.
function _hf_single_token_scores(prompt_ids, prepared, context)
    results = map(prepared.paths) do token_ids
        logprob = _hf_token_logprob(context, only(token_ids))
        (; token_ids=_hf_output_path(prepared, token_ids), token_logprobs=[logprob],
           logprob, mean_logprob=logprob)
    end
    return _hf_score_result(prompt_ids, results, prepared.ranking, 0)
end

function _hf_score_from_context(decode, prompt_ids, prepared, context, state)
    prepared.longest == 1 && return _hf_single_token_scores(prompt_ids, prepared, context)
    (; paths, ranking, vocab_size) = prepared
    order = _hf_path_order(prepared)
    scores = [Vector{Float64}(undef, length(path)) for path in paths]
    # Dynamic cache layers may change concrete storage type after prefill.
    # LIFO traversal also permits static caches to overwrite descendant slots
    # when the next sibling resumes at the parent's logical position.
    pending = UnitRange{Int}[]
    parents = Tuple{Int,Int,Any}[]
    host = cpu_device()
    lo, hi, depth = 1, length(paths), 1
    decode_steps = 0
    while true
        base = length(pending)
        _hf_score_prefix!(pending, scores, paths, order, lo, hi, depth, context)
        length(pending) > base && push!(parents, (base, depth, state))
        isempty(pending) && break
        group = pop!(pending)
        lo, hi = first(group), last(group)
        base, edge, parent = last(parents)
        length(pending) == base && pop!(parents)
        logits, state = decode(paths[order[lo]][edge], parent)
        context = _hf_logprob_context(_hf_scoring_column(logits, host, vocab_size))
        depth = edge + 1
        decode_steps += 1
    end

    results = map(paths, scores) do ids, values
        _hf_scored_continuation(_hf_output_path(prepared, ids), values)
    end
    return _hf_score_result(prompt_ids, results, ranking, decode_steps)
end

function _hf_scored_continuation(token_ids, token_logprobs)
    logprob = sum(token_logprobs)
    # Identical probabilities have the same mean at every length. A
    # rounded sum divided by the length can spuriously break such ties.
    mean_logprob = allequal(token_logprobs) ? first(token_logprobs) :
        logprob / length(token_ids)
    return (; token_ids, token_logprobs, logprob, mean_logprob)
end

"""
    score_hf_continuations(bundle, prompt, candidates; cache=:dynamic, ranking=:sum)

Score candidate continuations of a Qwen3 or GPT-2 text prompt under the raw
model distribution. Supply a nonempty vector or tuple of candidates. The
prompt and each candidate can be text or a nonempty sequence of one-based
token IDs. Text fragments are encoded independently, so include leading
spaces when needed. No separators, EOS tokens or generation filters are added.

Return `prompt_ids`, `results` in input order, `best_index`, `ranking` and
`decode_steps`. Each result contains `token_ids`, natural `token_logprobs`,
their sum `logprob` and their per-token average `mean_logprob`. Rank by
`:sum` or `:mean`, resolving ties in favor of the first candidate. These
are full-vocabulary scores, not probabilities normalized across candidates.

Only the final prompt position is projected to vocabulary logits.
The prompt is processed once. Each distinct nonempty proper prefix is
decoded once, counted in `decode_steps`. Duplicate candidates and candidates
that are prefixes of others are supported. Both `:dynamic` and `:static`
caches are local to the call. Use [`continuation_distribution`](@ref) for
relative weights over distinct candidates or [`continuation_consensus`](@ref)
to check whether different prompts favor the same candidate. For repeated
scoring of one prompt, pass the result of [`prepare_hf_scoring`](@ref)
and a new candidate list to `score_hf_continuations`. For repeated answer
lists, use [`prepare_hf_candidates`](@ref). Use [`top_hf_continuations`](@ref)
when only the best few candidates are needed.
"""
function score_hf_continuations(bundle, prompt, candidates;
                                cache=:dynamic, ranking=:sum, device=get_device(bundle.parameters))
    prompt_ids, prepared = _hf_text_scoring_inputs(bundle, prompt, candidates, cache, ranking)
    advance, logits, root = _hf_text_scoring_root(bundle, prompt_ids, prepared.longest, cache, device)
    return _hf_score_continuations(advance, prompt_ids, prepared, logits, root)
end

function _hf_text_scoring_inputs(bundle, prompt, candidates, cache, ranking)
    _hf_scoring_cache(cache)
    (; model, tokenizer) = bundle
    prompt_ids = _hf_scoring_prompt_ids(bundle, prompt)
    prepared = _hf_prepare_continuations(candidates, model.vocab_size; tokenizer, ranking)
    _hf_generation_limits(model, length(prompt_ids), prepared.longest)
    return prompt_ids, prepared
end

function _hf_scoring_prompt_ids(bundle, prompt)
    bundle.tokenizer isa Union{HFQwen3Tokenizer,HFGPT2Tokenizer} || throw(ArgumentError(
        "scoring requires an imported HuggingFace tokenizer bundle"))
    return _hf_continuation_ids(prompt, bundle.model.vocab_size, bundle.tokenizer)
end

function _hf_text_scoring_root(bundle, prompt_ids, limit, cache, device)
    (; model, parameters, states) = bundle
    initial = if cache === :dynamic
        init_kv_cache(model; batch_size=1)
    else
        # The last candidate token is scored without writing it to K/V.
        capacity = length(prompt_ids) + (limit - 1)
        init_static_kv_cache(model; batch_size=1, capacity,
                             dtype=eltype(parameters.token_embedding.weight), device)
    end
    logits, kv, st = prefill(model, parameters, states, prompt_ids, initial; device, logits_to_keep=1)
    function advance(id, parent)
        parent_kv, parent_st = parent
        values, child_kv, child_st = decode_step(model, parameters, parent_st, id, parent_kv; device)
        return values, (child_kv, child_st)
    end
    return advance, logits, (kv, st)
end
