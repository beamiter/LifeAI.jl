function _continuation_float(value, name)
    value isa Real && !(value isa Bool) || throw(ArgumentError("$name must be a real number"))
    x = try
        Float64(value)
    catch err
        err isa Union{InexactError,OverflowError,DomainError,MethodError} || rethrow()
        throw(ArgumentError("$name must be convertible to Float64"))
    end
    isfinite(x) || throw(ArgumentError("$name must be finite at Float64 precision"))
    return x
end

function _continuation_temperature(temperature)
    t = _continuation_float(temperature, "temperature")
    t > 0 || throw(ArgumentError("temperature must be positive"))
    return t
end

function _continuation_scaled_gap(score, peak, temperature)
    gap = score - peak
    isfinite(gap) && return gap / temperature
    # Opposite signs can overflow the difference. Dividing the operands
    # separately can still lose a representable result near floatmax.
    # Keep this rare fallback independent of the caller's BigFloat precision.
    return setprecision(BigFloat, 256) do
        Float64((BigFloat(score) - BigFloat(peak)) / temperature)
    end
end

_continuation_scores(report) = _continuation_scores!(Int[], Float64[], report)

# On small multiple-choice questions the retained indices already serve as
# a short lookup table. Bound the linear scan and hash larger reports.
function _continuation_slot(rows, indices, ids)
    for slot in eachindex(indices)
        rows[begin + (indices[slot] - 1)].token_ids == ids && return slot
    end
    return length(indices) + 1
end

function _continuation_scores!(indices, scores, report)
    report isa NamedTuple && haskey(report, :ranking) && haskey(report, :results) &&
        report.results isa AbstractVector ||
        throw(ArgumentError("expected a continuation scoring report"))
    n = _sampling_length(report.results, "results")
    haskey(report, :indices) && throw(ArgumentError(
        "a distribution requires complete input-order scores from score_hf_continuations"))
    ranking = report.ranking
    _hf_check_ranking(ranking)

    # Keep raw scores until all duplicates have been checked. Compare before
    # scaling, since temperature or underflow can make distinct scores tie.
    empty!(indices)
    empty!(scores)
    seen = n <= 8 ? nothing : Dict{Vector{Int},Int}()
    winner = total = 0
    for (i, row) in enumerate(report.results)
        row isa NamedTuple && haskey(row, :token_ids) &&
            row.token_ids isa Vector{Int} && !isempty(row.token_ids) ||
            throw(ArgumentError("expected scored continuations with nonempty token IDs"))
        total += length(row.token_ids)
        total <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
            "candidates exceed the total limit of $MAX_SAMPLING_VOCAB_SIZE IDs"))
        all(>(0), row.token_ids) || throw(ArgumentError("token IDs must be positive"))
        raw = ranking === :sum ? get(row, :logprob, nothing) : get(row, :mean_logprob, nothing)
        score = _continuation_float(raw, "candidate score")
        slot = isnothing(seen) ? _continuation_slot(report.results, indices, row.token_ids) :
                                get!(seen, row.token_ids, length(indices) + 1)
        if slot <= length(indices)
            scores[slot] == score || throw(ArgumentError(
                "duplicate candidates have inconsistent scores"))
            continue
        end
        push!(indices, i)
        push!(scores, score)
        (winner == 0 || score > scores[winner]) && (winner = slot)
    end
    return (; indices, scores, winner, ranking)
end

# Several tail probabilities can round individually to zero while their
# total, or their combined entropy, still fits in Float64. Scale the tail
# by a power of two and round to the subnormal range only after summing.
function _continuation_tiny_tail(f, logprobs, winner)
    scale = floatmin(Float64)
    total = sum(eachindex(logprobs)) do i
        lp = logprobs[i]
        i == winner || !isfinite(lp) ? 0.0 : exp(lp - log(scale)) * f(lp)
    end
    return total * scale
end

# One-shot callers reuse scores as the log-probability buffer. Calibration
# keeps the raw scores unchanged and supplies separate scratch across trials.
function _normalize_continuations!(probabilities, logprobs, scores, winner, temperature)
    peak = scores[winner]
    for i in eachindex(logprobs)
        logprobs[i] = _continuation_scaled_gap(scores[i], peak, temperature)
    end
    probabilities .= exp.(logprobs)
    # Separate one unit of mass so even a tiny tail affects the winning log
    # probability. Keep logs independent of underflow in the probabilities.
    tail = sum(@view probabilities[1:winner-1]) + sum(@view probabilities[winner+1:end])
    if length(scores) > 2 && tail < length(scores) * floatmin(Float64)
        tail = _continuation_tiny_tail(one, logprobs, winner)
    end
    logprobs .-= log1p(tail)
    probabilities ./= 1 + tail
    return nothing
end

function _continuation_distribution(report, temperature)
    (; indices, scores, winner, ranking) = _continuation_scores(report)
    logprobs = scores
    probabilities = similar(scores)
    _normalize_continuations!(probabilities, logprobs, scores, winner, temperature)
    entropy = if -logprobs[winner] < length(scores) * floatmin(Float64)
        # In this range the winning probability rounds to one.
        _continuation_tiny_tail(-, logprobs, winner) - logprobs[winner]
    else
        sum(eachindex(probabilities)) do i
            p, lp = probabilities[i], logprobs[i]
            iszero(p) ? 0.0 : -p * lp
        end
    end
    return (; indices, probabilities, logprobs, best_index=indices[winner],
            entropy, ranking, temperature)
end

"""
    continuation_distribution(report; temperature=1)
    continuation_distribution(reports; temperature=1)

Normalize the complete, input-order results of [`score_hf_continuations`](@ref)
over distinct token sequences. Each weight is proportional to
`exp(score / temperature)`, using the report's total log probability
(`:sum`) or mean per token (`:mean`). Temperature must be positive and finite
at Float64 precision. Ranked subsets from [`top_hf_continuations`](@ref) are
rejected because omitted candidates change the normalization.

Return the first input `indices` in original order, aligned `probabilities`
and natural `logprobs`, the winning original `best_index` (first on ties),
Shannon `entropy` in nats, `ranking` and `temperature`. Read the winning
weight as `d.probabilities[findfirst(==(d.best_index), d.indices)]`.
Duplicate sequences must agree on their selected score. One distinct candidate
has probability one. The weights describe relative preference within the choices
and do not measure absolute confidence or factual accuracy. To evaluate the
original scoring reports against known answers, use [`evaluate_continuations`](@ref).

A nonempty vector or tuple of reports returns a vector of independent
distributions in order. Reports may use different candidates and rankings.
Each batch accepts up to 1,000,000 reports. As in scoring, each report
accepts up to 1,000,000 candidate token IDs, including repeats.
"""
function continuation_distribution(report; temperature=1)
    t = _continuation_temperature(temperature)
    if report isa Union{AbstractVector,Tuple}
        n = _sampling_length(report, "reports")
        # Return a plain vector even for views that preserve offset axes.
        return [_continuation_distribution(report[begin + i], t) for i in 0:(n - 1)]
    end
    return _continuation_distribution(report, t)
end
