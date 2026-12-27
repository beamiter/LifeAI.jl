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

# Rank the actual Float64 log probabilities: distinct logits can round to
# the same score. Keep the score beside its negated input index, so each
# path is read once and exact ties favor the earlier candidate.
function _hf_top_single_tokens(paths, context, k)
    if k <= 16
        top = Vector{Tuple{Float64,Int}}(undef, k)
        for i in eachindex(paths)
            score = _hf_token_logprob(context, only(paths[i]))
            i > k && !isless(top[k][1], score) && continue
            pos = min(i, k)
            while pos > 1 && isless(top[pos - 1][1], score)
                top[pos] = top[pos - 1]
                pos -= 1
            end
            top[pos] = (score, -i)
        end
        return top
    end

    # Batch at most k challengers to avoid shifting a long list on every
    # replacement. The cutoff can only improve as more candidates arrive.
    top = Vector{Tuple{Float64,Int}}(undef, min(2k, length(paths)))
    for i in 1:k
        top[i] = (_hf_token_logprob(context, only(paths[i])), -i)
    end
    worst = minimum(first, view(top, 1:k))
    count = k
    for i in (k + 1):length(paths)
        score = _hf_token_logprob(context, only(paths[i]))
        isless(worst, score) || continue
        count += 1
        top[count] = (score, -i)
        if count == length(top) && i < length(paths)
            sort!(top; alg=PartialQuickSort(1:k), rev=true)
            worst = top[k][1]
            count = k
        end
    end
    sort!(resize!(top, count); alg=PartialQuickSort(1:k), rev=true)
    return resize!(top, k)
end

function _hf_top_from_context(advance, prompt_ids, prepared, context, state, k)
    (; paths, ranking, vocab_size, longest) = prepared
    if longest == 1
        top = _hf_top_single_tokens(paths, context, k)
        indices = [-entry[2] for entry in top]
        results = map(indices, top) do i, entry
            _hf_scored_continuation(_hf_output_path(prepared, paths[i]), [entry[1]])
        end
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

function _hf_check_top_count(count, available, distinct)
    1 <= count <= available && return
    if distinct && count > available
        needed = count == 2 ? "two" : string(count)
        throw(ArgumentError("at least $needed distinct candidates are required"))
    end
    throw(ArgumentError("k must be in 1:length(candidates)"))
end

# Collapse token-equivalent answers before pruning. Deduplicating the
# winners afterwards could leave fewer than k rows, or prune a valid winner.
function _hf_top_choices(prepared, k, distinct)
    distinct isa Bool || throw(ArgumentError("distinct must be a Bool"))
    count = _strict_host_int(k, "k")
    _hf_check_top_count(count, length(prepared.paths), distinct)
    distinct || return prepared, count, nothing
    if haskey(prepared, :set)
        set = prepared.set
        original = set._original
        choices = merge(prepared, (; paths=set._distinct, order=set._distinct_order))
    else
        paths = prepared.paths
        original = unique(i -> paths[i], eachindex(paths))
        choices = merge(prepared, (; paths=paths[original]))
    end
    _hf_check_top_count(count, length(original), true)
    return choices, count, original
end

function _hf_restore_top_indices!(top, original)
    # The search returns a fresh vector, independent of the candidate set.
    isnothing(original) && return top
    for i in eachindex(top.indices)
        top.indices[i] = original[top.indices[i]]
    end
    return top
end

function _hf_top_prepared(prompt, choices, count, original)
    top = lock(prompt.guard) do
        _hf_top_from_context(prompt.advance, copy(prompt.prompt_ids), choices,
                             prompt.context, prompt.root, count)
    end
    return _hf_restore_top_indices!(top, original)
end

"""
    top_hf_continuations(prompt::HFScoringPrompt, candidates; k=1, ranking=:sum, distinct=false)
    top_hf_continuations(prompts, candidates; k=1, ranking=:sum, distinct=false)
    top_hf_continuations(bundle, prompt, candidates; k=1, ranking=:sum, distinct=false, cache=:dynamic)

Select the exact top `k` answers from a prepared prompt or a Qwen3 or GPT-2
text bundle. The latter prepares the prompt once per call. Rank by total log
probability (`:sum`) or mean log probability per token (`:mean`). Ties keep
input order. Duplicates occupy separate positions by default. With
`distinct=true`, identical token ID sequences count once and refer to
their first input index. Supply a positive integer `k` no larger than
the number of eligible candidates. All candidate IDs and lengths are validated.
Reuse a fixed list with [`prepare_hf_candidates`](@ref).

Return `prompt_ids`, one-based input `indices` in rank order, corresponding
`results` as in [`score_hf_continuations`](@ref), `ranking`, and the actual
number of `decode_steps`. A branch is skipped only if its best possible score
is below the current cutoff. The worst case visits every proper prefix.

A nonempty vector or tuple of prepared prompts returns a vector of
independent reports in input order. The prompts share candidate validation,
ordering and optional deduplication as for [`score_hf_continuations`](@ref).
Each prompt keeps its own scores and pruning cutoff.
"""
function top_hf_continuations(prompt::HFScoringPrompt, candidates;
                              k=1, ranking=:sum, distinct=false)
    prepared = _hf_prompt_continuations(prompt, candidates, ranking)
    choices, count, original = _hf_top_choices(prepared, k, distinct)
    return _hf_top_prepared(prompt, choices, count, original)
end

function top_hf_continuations(bundle, prompt, candidates; k=1, ranking=:sum, distinct=false,
                              cache=:dynamic, device=get_device(bundle.parameters))
    prompt_ids, prepared = _hf_text_scoring_inputs(bundle, prompt, candidates, cache, ranking)
    choices, count, original = _hf_top_choices(prepared, k, distinct)
    advance, logits, root = _hf_text_scoring_root(bundle, prompt_ids, prepared.longest, cache, device)
    column = _hf_scoring_column(logits, cpu_device(), prepared.vocab_size)
    top = _hf_top_from_context(advance, prompt_ids, choices, _hf_logprob_context(column),
                               root, count)
    return _hf_restore_top_indices!(top, original)
end

function top_hf_continuations(prompts::Union{AbstractVector,Tuple}, candidates;
                              k=1, ranking=:sum, distinct=false)
    return _hf_top_group(identity, prompts, candidates, k, ranking, distinct)
end

function _hf_top_group(f, prompts, candidates, k, ranking, distinct)
    group, prepared = _hf_prompt_group(prompts, candidates, ranking)
    choices, count, original = _hf_top_choices(prepared, k, distinct)
    return _hf_map_prompts(group, choices) do prompt, inputs
        f(_hf_top_prepared(prompt, inputs, count, original))
    end
end
