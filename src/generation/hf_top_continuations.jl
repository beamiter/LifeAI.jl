# A branch holds a contiguous range of lexicographically sorted paths.
# Delay its decoder call until after checking the latest completed winners.
struct _HFContinuationBranch
    lo::Int
    hi::Int
    value::Float64
    partial::Float64
    bound::Float64
end

# Every future log probability is nonpositive. Accumulate partial sums toward
# zero (nextfloat also handles overflow to -Inf). Full scoring uses sum, which
# can regroup additions. Allow for at most n roundings toward zero of the
# negative terms, each with relative error <= eps(Float64). Subnormal sums of
# same-sign floats are exact. A strict cutoff retains all possible ties.
function _hf_branch_bound(partial, longest, ranking)
    upper = partial * (1 - longest * eps(Float64))
    return ranking === :sum ? upper : upper / longest
end

# Keep the worst retained key at the root. Negated input indices break score
# ties even when sibling branches finish out of input order.
function _hf_offer_top!(heap, key, k)
    score, index, scratch = key
    if length(heap) < k
        push!(heap, (score, index, copy(scratch)))
        length(heap) == k && sort!(heap)
        return
    end
    isless(first(heap), key) || return
    # Each slot owns its scores, even for duplicates. Reuse the evicted
    # vector and never allocate a score vector for a rejected candidate.
    scores = resize!(first(heap)[3], length(scratch))
    key = (score, index, copyto!(scores, scratch))
    i = 1
    while 2i <= k
        child = 2i
        child < k && isless(heap[child + 1], heap[child]) && (child += 1)
        isless(heap[child], key) || break
        heap[i] = heap[child]
        i = child
    end
    heap[i] = key
    return
end

function _hf_top_children!(pending, heap, scratch, prepared, order,
                           lo, hi, depth, partial, context, k, defer_largest)
    (; paths, ranking) = prepared
    # Match exhaustive scoring's sum(::Vector{Float64}) exactly. The first
    # depth - 1 scores belong to this parent. Every pending sibling resumes
    # at this depth or earlier, and overwrites its own edge before descent.
    resize!(scratch, depth)
    base = length(pending)
    while lo <= hi
        id = paths[order[lo]][depth]
        value = _hf_token_logprob(context, id)
        stop = lo + 1
        while stop <= hi && paths[order[stop]][depth] == id
            stop += 1
        end

        # Shorter paths precede extensions. Score each finished path once
        # and admit its duplicates separately, preserving their input indices.
        if length(paths[order[lo]]) == depth
            scratch[depth] = value
            row = _hf_scored_continuation(paths[order[lo]], scratch)
            score = ranking === :sum ? row.logprob : row.mean_logprob
            while lo < stop && length(paths[order[lo]]) == depth
                index = order[lo]
                _hf_offer_top!(heap, (score, -index, scratch), k)
                lo += 1
            end
        end
        if lo < stop
            prefix = min(0.0, nextfloat(partial + value))
            longest = maximum(i -> length(paths[order[i]]), lo:(stop - 1))
            bound = _hf_branch_bound(prefix, longest, ranking)
            if length(heap) < k || bound >= first(heap)[1]
                push!(pending, _HFContinuationBranch(lo, stop - 1, value, prefix, bound))
            end
        end
        lo = stop
    end
    length(pending) <= base + 1 && return
    # Visit promising siblings first. Once the parent stack reaches log2(N),
    # defer the largest sibling instead, so every additional live parent
    # reduces the number of paths in its active child by at least half.
    siblings = view(pending, (base + 1):length(pending))
    sort!(siblings; by=branch -> branch.bound)
    if defer_largest
        largest = argmax(i -> siblings[i].hi - siblings[i].lo, eachindex(siblings))
        siblings[1], siblings[largest] = siblings[largest], siblings[1]
    end
    return
end

function _hf_top_from_context(advance, prompt_ids, prepared, context, state, k)
    (; paths, ranking, vocab_size, longest) = prepared
    if longest == 1
        values = [_hf_token_logprob(context, only(ids)) for ids in paths]
        indices = collect(_stable_topk_order(values, k))
        results = [_hf_scored_continuation(_hf_output_path(prepared, paths[i]), [values[i]]) for i in indices]
        return (; prompt_ids, indices, results, ranking, decode_steps=0)
    end

    order = _hf_path_order(prepared)
    pending = _HFContinuationBranch[]
    parents = Tuple{Int,Int,Any}[]
    parent_limit = ndigits(length(paths); base=2)
    scratch = sizehint!(Float64[], longest)
    # Only retained winners keep their per-token scores alive. Every index
    # occurs once, so tuple comparisons never need the score vector.
    heap = sizehint!(Tuple{Float64,Int,Vector{Float64}}[], k)
    host = cpu_device()
    lo, hi, depth = 1, length(paths), 1
    partial = 0.0
    decode_steps = 0
    while true
        base = length(pending)
        _hf_top_children!(pending, heap, scratch, prepared, order,
            lo, hi, depth, partial, context, k, length(parents) >= parent_limit)
        length(pending) > base && push!(parents, (base, depth, state))
        advanced = false
        while !isempty(pending)
            branch = pop!(pending)
            base, edge, parent = last(parents)
            length(pending) == base && pop!(parents)
            length(heap) == k && branch.bound < first(heap)[1] && continue
            lo, hi = branch.lo, branch.hi
            scratch[edge] = branch.value
            logits, state = advance(paths[order[lo]][edge], parent)
            context = _hf_logprob_context(_hf_scoring_column(logits, host, vocab_size))
            partial, depth = branch.partial, edge + 1
            decode_steps += 1
            advanced = true
            break
        end
        # A popped final child still has to be scored before terminating.
        advanced || break
    end
    indices = [-entry[2] for entry in sort!(heap; rev=true)]
    results = map(indices, heap) do i, entry
        _hf_scored_continuation(_hf_output_path(prepared, paths[i]), entry[3])
    end
    return (; prompt_ids, indices, results, ranking, decode_steps)
end

function _hf_top_count(k, prepared)
    count = _strict_host_int(k, "k")
    1 <= count <= length(prepared.paths) || throw(ArgumentError(
        "k must be in 1:length(candidates)"))
    return count
end

"""
    top_hf_continuations(prompt::HFScoringPrompt, candidates; k=1, ranking=:sum)
    top_hf_continuations(bundle, prompt, candidates; k=1, ranking=:sum, cache=:dynamic)

Select the exact top `k` answers from a prepared prompt or a Qwen3 or GPT-2
text bundle. The latter prepares the prompt once per call. Rank by total log
probability (`:sum`) or mean log probability per token (`:mean`). Ties keep
input order and duplicates occupy separate positions. Supply an integer
`1 ≤ k ≤ length(candidates)`. All candidate IDs and lengths are validated.
Reuse a fixed list with [`prepare_hf_candidates`](@ref).

Return `prompt_ids`, one-based input `indices` in rank order, corresponding
`results` as in [`score_hf_continuations`](@ref), `ranking`, and the actual
number of `decode_steps`. A branch is skipped only if its best possible score
is below the current cutoff. The worst case visits every proper prefix.
"""
function top_hf_continuations(prompt::HFScoringPrompt, candidates; k=1, ranking=:sum)
    prepared = _hf_prompt_continuations(prompt, candidates, ranking)
    count = _hf_top_count(k, prepared)
    return lock(prompt.guard) do
        _hf_top_from_context(prompt.advance, copy(prompt.prompt_ids), prepared,
                             prompt.context, prompt.root, count)
    end
end

function top_hf_continuations(bundle, prompt, candidates; k=1, ranking=:sum,
                              cache=:dynamic, device=get_device(bundle.parameters))
    prompt_ids, prepared = _hf_text_scoring_inputs(bundle, prompt, candidates, cache, ranking)
    count = _hf_top_count(k, prepared)
    advance, logits, root = _hf_text_scoring_root(bundle, prompt_ids, prepared.longest, cache, device)
    column = _hf_scoring_column(logits, cpu_device(), prepared.vocab_size)
    return _hf_top_from_context(advance, prompt_ids, prepared, _hf_logprob_context(column),
                                root, count)
end
