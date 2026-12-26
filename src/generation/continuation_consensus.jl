function _hf_check_min_margin(min_margin)
    min_margin isa Real && !(min_margin isa Bool) && isfinite(min_margin) && min_margin >= 0 ||
        throw(ArgumentError("min_margin must be a nonnegative finite number"))
    return nothing
end

# Compare only within a prompt. Offsets in the raw scores of different
# prompts are arbitrary, and repeated labels must not count as alternatives.
function _continuation_winner(report, candidates, ranking)
    report.ranking === ranking || throw(ArgumentError(
        "all reports must use the same ranking"))
    rows = report.results
    length(rows) == length(candidates) || throw(ArgumentError(
        "all reports must score the same candidates"))
    field = ranking === :sum ? :logprob : :mean_logprob
    seen = Dict{Vector{Int},Float64}()
    top = second = -Inf
    best = 0
    for (i, row) in enumerate(rows)
        row isa NamedTuple && haskey(row, :token_ids) && haskey(row, field) &&
            row.token_ids isa Vector{Int} && !isempty(row.token_ids) ||
            throw(ArgumentError("expected scored continuations with nonempty token IDs"))
        row.token_ids == candidates[i].token_ids || throw(ArgumentError(
            "candidate token IDs and order must match across reports"))
        raw = getproperty(row, field)
        raw isa Real && !(raw isa Bool) || throw(ArgumentError("expected numeric scores"))
        score = Float64(raw)
        isfinite(score) || throw(ArgumentError("candidate scores must be finite"))
        if haskey(seen, row.token_ids)
            seen[row.token_ids] == score || throw(ArgumentError(
                "duplicate candidates have inconsistent scores"))
            continue
        end
        seen[row.token_ids] = score
        if score > top
            best, top, second = i, score, top
        else
            second = max(second, score)
        end
    end
    isfinite(second) || throw(ArgumentError("at least two distinct candidates are required"))
    return best, top - second
end

"""
    continuation_consensus(reports; min_margin=0)

Choose a candidate only if every scoring report has the same unique winner
and its lead over the next distinct answer is at least `min_margin` in
each report. Supply a nonempty vector or tuple of results from
[`score_hf_continuations`](@ref) or its vision or deployment counterparts.
Use the same tokenizer, candidate IDs in the same order, and ranking in
every report. At least two distinct candidates are required. Supply complete
input-order reports. Ranked subsets from [`top_hf_continuations`](@ref) can
omit the next distinct answer and are rejected. To compute agreement from
prepared prompts directly, use [`decide_hf_continuation`](@ref).

Return `best_index` (or `nothing` on abstention), `reason` (`:accepted`,
`:tie`, `:disagreement` or `:low_margin`), and the per-report `winners` and
`margins` in input order. A tie takes precedence over disagreement, then
the margin threshold applies. Scores are in natural log units for `:sum`
or natural log units per token for `:mean`. Duplicate paths count once.
Agreement measures sensitivity to the supplied prompts, not factual accuracy.
"""
function continuation_consensus(reports; min_margin=0)
    reports isa Union{AbstractVector,Tuple} && !isempty(reports) ||
        throw(ArgumentError("reports must be a nonempty vector or tuple"))
    _hf_check_min_margin(min_margin)
    all(report -> report isa NamedTuple && haskey(report, :ranking) &&
        haskey(report, :results) && report.results isa AbstractVector, reports) ||
        throw(ArgumentError("expected continuation scoring reports"))
    # A top-k result is in rank order. Treating its first row as original
    # candidate 1 could silently return the wrong answer.
    any(report -> haskey(report, :indices), reports) && throw(ArgumentError(
        "consensus requires complete input-order scores from score_hf_continuations"))
    ranking = first(reports).ranking
    ranking === :sum || ranking === :mean || throw(ArgumentError("ranking must be :sum or :mean"))
    candidates = first(reports).results
    length(candidates) >= 2 || throw(ArgumentError("at least two distinct candidates are required"))
    winners, margins = Int[], Float64[]
    for report in reports
        best, margin = _continuation_winner(report, candidates, ranking)
        push!(winners, best)
        push!(margins, margin)
    end
    return _hf_consensus_summary(winners, margins, min_margin)
end

function _hf_consensus_summary(winners, margins, min_margin)
    reason = if any(iszero, margins)
        :tie
    elseif !allequal(winners)
        :disagreement
    elseif minimum(margins) < min_margin
        :low_margin
    else
        :accepted
    end
    best_index = reason === :accepted ? first(winners) : nothing
    return (; best_index, reason, winners, margins)
end
