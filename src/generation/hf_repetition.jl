# Validate once, before prefill. Policies can be shared by a batch, histories
# cannot: a padded slot or a token from another chat must never affect a score.
struct _HFRepetitionPolicy
    penalty::Float32
    window::Union{Nothing,Int}
    penalize_prompt::Bool
end

function _hf_repetition_policy(penalty, window, penalize_prompt)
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
    return _HFRepetitionPolicy(p, window, penalize_prompt)
end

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
    # Keep counts only to distinguish eviction of a duplicate from eviction
    # of the last occurrence. Each distinct ID is adjusted exactly once.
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
    policy.penalty == 1f0 && return nothing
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

function _hf_repetition_scores(values, history::_HFRepetitionHistory)
    isempty(history.counts) && return values
    # The host view can alias the model's prefill logits. Reuse scratch for
    # Float32 and retain the existing BF16 widening path on older LLVM.
    scores = if eltype(values) === Float32
        copyto!(resize!(history.scores, length(values)), values)
    else
        _sampling_float32(values)
    end
    penalty = history.policy.penalty
    for id in keys(history.counts)
        value = scores[id]
        scores[id] = value < 0 ? value * penalty : value / penalty
    end
    return scores
end

_hf_record_choice!(::Nothing, id, trace) = (id, trace)

function _hf_record_choice!(history::_HFRepetitionHistory, id, trace)
    (; penalty, window, penalize_prompt) = history.policy
    info = (; repetition_penalty=penalty, repetition_window=window, penalize_prompt,
        penalized_count=length(history.counts))
    _hf_remember!(history, id)
    return id, merge(trace, info)
end
