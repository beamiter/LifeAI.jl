# Validate once, before prefill. Policies can be shared by a batch, histories
# cannot: a padded slot or a token from another chat must never affect a score.
struct _HFRepetitionPolicy
    penalty::Float32
    presence_penalty::Float32
    frequency_penalty::Float32
    window::Union{Nothing,Int}
    penalize_prompt::Bool
end

function _hf_additive_penalty(value, name)
    value isa Real && !(value isa Bool) && isfinite(value) && -2 <= value <= 2 ||
        throw(ArgumentError("$name must be a finite real number in [-2, 2]"))
    resolved = Float32(value)
    !iszero(value) && iszero(resolved) && throw(ArgumentError(
        "$name must remain nonzero at Float32 precision"))
    return resolved
end

function _hf_repetition_policy(penalty, window, penalize_prompt;
                               presence_penalty=0f0, frequency_penalty=0f0)
    penalty isa Real && !(penalty isa Bool) && isfinite(penalty) && penalty > 0 ||
        throw(ArgumentError("repetition_penalty must be finite and positive"))
    p = Float32(penalty)
    isfinite(p) && p > 0 || throw(ArgumentError(
        "repetition_penalty must remain finite and positive at Float32 precision"))
    if window !== nothing
        window = _strict_host_int(window, "repetition_window")
        window > 0 || throw(ArgumentError("repetition_window must be positive"))
    end
    penalize_prompt isa Bool || throw(ArgumentError("penalize_prompt must be a Bool"))
    presence = _hf_additive_penalty(presence_penalty, "presence_penalty")
    frequency = _hf_additive_penalty(frequency_penalty, "frequency_penalty")
    return _HFRepetitionPolicy(p, presence, frequency, window, penalize_prompt)
end

_hf_additive_enabled(policy) = !iszero(policy.presence_penalty) || !iszero(policy.frequency_penalty)
_hf_repetition_enabled(policy) = policy.penalty != 1f0 || _hf_additive_enabled(policy)

mutable struct _HFRepetitionHistory
    policy::_HFRepetitionPolicy
    counts::Dict{Int,Int}
    ring::Vector{Int}
    cursor::Int
    scores::Vector{Float32}
end

function _hf_remember!(history::_HFRepetitionHistory, id::Int)
    (; counts, ring, cursor) = history
    window = history.policy.window
    # Evict just one occurrence. The remaining count controls both the
    # frequency adjustment and whether the presence penalty still applies.
    if window !== nothing
        if length(ring) < window
            push!(ring, id)
        else
            old = ring[cursor]
            counts[old] -= 1
            iszero(counts[old]) && delete!(counts, old)
            ring[cursor] = id
            history.cursor = cursor == window ? 1 : cursor + 1
        end
    end
    counts[id] = get(counts, id, 0) + 1
    return nothing
end

function _hf_repetition_history(policy::_HFRepetitionPolicy, prompt)
    _hf_repetition_enabled(policy) || return nothing
    history = _HFRepetitionHistory(policy, Dict{Int,Int}(), Int[], 1, Float32[])
    if policy.penalize_prompt
        n = min(length(prompt), something(policy.window, length(prompt)))
        for i in (length(prompt) - n + 1):length(prompt)
            _hf_remember!(history, prompt[i])
        end
    end
    return history
end

_hf_repetition_scores(values, ::Nothing) = values

function _hf_repetition_scores(values, history::_HFRepetitionHistory, suppressed=())
    isempty(history.counts) && return values
    # The host view can alias the model's prefill logits. Keep the raw
    # scores intact for log probabilities, captures and cache replay.
    scores = _sampling_float32!(history.scores, values)
    (; penalty, presence_penalty, frequency_penalty) = history.policy
    additive = _hf_additive_enabled(history.policy)
    for (id, count) in history.counts
        # Preserve raw validation, but a blocked ID must not overflow
        # during an adjustment that cannot affect this choice.
        id in suppressed && continue
        value = scores[id]
        adjusted = value < 0 ? value * penalty : value / penalty
        if additive
            adjusted -= presence_penalty + frequency_penalty * count
        end
        scores[id] = adjusted
    end
    return scores
end

_hf_record_choice!(::Nothing, id, trace) = (id, trace)

function _hf_record_choice!(history::_HFRepetitionHistory, id, trace)
    (; penalty, window, penalize_prompt) = history.policy
    info = (; repetition_penalty=penalty, repetition_window=window, penalize_prompt,
        penalized_count=length(history.counts))
    if _hf_additive_enabled(history.policy)
        (; presence_penalty, frequency_penalty) = history.policy
        info = merge(info, (; presence_penalty, frequency_penalty))
    end
    _hf_remember!(history, id)
    return id, merge(trace, info)
end
