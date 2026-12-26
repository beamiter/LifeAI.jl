# Collapse token-equivalent answers before pruning. Asking for two rows
# without doing this first could return two copies of the same winner.
function _hf_distinct_choices(prepared)
    paths = prepared.paths
    original = haskey(prepared, :set) ? prepared.set._original :
        unique(i -> paths[i], eachindex(paths))
    length(original) >= 2 || throw(ArgumentError(
        "at least two distinct candidates are required"))
    if haskey(prepared, :set)
        set = prepared.set
        return merge(prepared, (; paths=set._distinct, order=set._distinct_order)), original
    end
    return merge(prepared, (; paths=paths[original])), original
end

function _hf_continuation_decision(top, original, min_margin)
    field = top.ranking === :sum ? :logprob : :mean_logprob
    best, second = (getproperty(row, field) for row in top.results)
    isfinite(best) && isfinite(second) || throw(ArgumentError(
        "a decision requires two finite candidate scores"))
    margin = best - second
    reason = iszero(margin) ? :tie : margin < min_margin ? :low_margin : :accepted
    indices = original[top.indices]
    best_index = reason === :accepted ? first(indices) : nothing
    return (; top.prompt_ids, indices, top.results, top.ranking, top.decode_steps,
            margin, reason, best_index)
end

function _hf_decide_prepared(prompt, distinct, original, min_margin)
    top = lock(prompt.guard) do
        _hf_top_from_context(prompt.advance, copy(prompt.prompt_ids), distinct,
                             prompt.context, prompt.root, 2)
    end
    return _hf_continuation_decision(top, original, min_margin)
end

"""
    decide_hf_continuation(prompt::HFScoringPrompt, candidates; ranking=:sum, min_margin=0)
    decide_hf_continuation(bundle, prompt, candidates; ranking=:sum, min_margin=0, cache=:dynamic)
    decide_hf_continuation(prompts, candidates; ranking=:sum, min_margin=0)

Find the two highest-scoring **distinct** token sequences using the exact
search from [`top_hf_continuations`](@ref). Supply at least two different
token sequences. Duplicates refer to the first matching input index.
Choose by total log probability (`:sum`) or mean per token (`:mean`).
A [`HFCandidateSet`](@ref) reuses the same token IDs across all prompts.

A single prompt returns `indices` and `results` in rank order, `prompt_ids`,
`ranking`, `decode_steps`, the score difference `margin`, and `reason`.
Only `:accepted` returns a `best_index`. A tie or a lead below the finite,
nonnegative `min_margin` returns `nothing` with `:tie` or `:low_margin`.
Both selected scores must be finite.

A nonempty vector or tuple of prepared prompts checks the same candidate
list across prompts. Use compatible tokenizers with matching token IDs.
The result has the fields of [`continuation_consensus`](@ref), plus the
individual `reports` and the total `decode_steps`. Different winners yield
`:disagreement` unless a tie takes precedence.
"""
function decide_hf_continuation(prompt::HFScoringPrompt, candidates;
                                ranking=:sum, min_margin=0)
    _hf_check_min_margin(min_margin)
    prepared = _hf_prompt_continuations(prompt, candidates, ranking)
    distinct, original = _hf_distinct_choices(prepared)
    return _hf_decide_prepared(prompt, distinct, original, min_margin)
end

function decide_hf_continuation(bundle, prompt, candidates; ranking=:sum,
                                min_margin=0, cache=:dynamic, device=get_device(bundle.parameters))
    _hf_check_min_margin(min_margin)
    ids, prepared = _hf_text_scoring_inputs(bundle, prompt, candidates, cache, ranking)
    distinct, original = _hf_distinct_choices(prepared)
    advance, logits, root = _hf_text_scoring_root(bundle, ids, prepared.longest, cache, device)
    column = _hf_scoring_column(logits, cpu_device(), prepared.vocab_size)
    top = _hf_top_from_context(advance, ids, distinct, _hf_logprob_context(column), root, 2)
    return _hf_continuation_decision(top, original, min_margin)
end

function decide_hf_continuation(prompts::Union{AbstractVector,Tuple}, candidates;
                                ranking=:sum, min_margin=0)
    _hf_check_min_margin(min_margin)
    !isempty(prompts) && all(p -> p isa HFScoringPrompt, prompts) ||
        throw(ArgumentError("expected a nonempty collection of prepared scoring prompts"))
    # Check every prompt before touching any decoder. Reuse tokenization
    # when possible, but never assume that two tokenizers encode alike.
    first_prompt = first(prompts)
    prepared = _hf_prompt_continuations(first_prompt, candidates, ranking)
    distinct, original = _hf_distinct_choices(prepared)
    for prompt in Iterators.drop(prompts, 1)
        _hf_check_candidate_limit(prompt, prepared.longest)
        if candidates isa HFCandidateSet
            _hf_check_candidate_vocab(candidates, prompt.vocab_size)
        elseif prompt.tokenizer !== first_prompt.tokenizer || prompt.vocab_size != first_prompt.vocab_size
            other = _hf_prompt_continuations(prompt, candidates, ranking)
            other.paths == prepared.paths || throw(ArgumentError(
                "candidate token IDs and order must match across prompts"))
        end
    end

    reports = map(collect(prompts)) do prompt
        # Models can pad the same token vocabulary to different widths.
        inputs = merge(distinct, (; prompt.vocab_size))
        report = _hf_decide_prepared(prompt, inputs, original, min_margin)
        # A reusable set already returns owned paths. A raw list was
        # tokenized once for the group and still needs per-report copies.
        candidates isa HFCandidateSet && return report
        rows = [merge(row, (; token_ids=copy(row.token_ids))) for row in report.results]
        merge(report, (; results=rows))
    end
    winners = [first(report.indices) for report in reports]
    margins = [report.margin for report in reports]
    decision = _hf_consensus_summary(winners, margins, min_margin)
    return (; decision..., reports, decode_steps=sum(r -> r.decode_steps, reports))
end
