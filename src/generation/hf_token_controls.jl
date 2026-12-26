# One snapshot per request. Columns that inherit the same settings may share
# this scratch because host choices run sequentially and traces own copies.
struct _HFTokenPolicy
    allowed_token_ids::Union{Nothing,Vector{Int}}
    logit_bias::Union{Nothing,Dict{Int,Float32}}
    scores::Union{Nothing,Vector{Float32}}
    allowed_token_sequences::Union{Nothing,_HFTokenTrie}
end

function _hf_control_token_id(value, vocab_size, name)
    id = _strict_host_int(value, name)
    1 <= id <= vocab_size || throw(ArgumentError("$name must be in 1:$vocab_size"))
    return id
end

# The positional argument is internal to batch overrides. Prepared candidates
# share a read-only trie. Scores and sequence cursors stay request-local.
function _hf_token_policy(vocab_size, inherited::Union{Nothing,_HFTokenTrie}=nothing;
                          allowed_token_ids=nothing, logit_bias=nothing,
                          allowed_token_sequences=nothing)
    sequences = allowed_token_sequences === nothing ? inherited :
        _hf_token_trie(allowed_token_sequences, vocab_size)
    allowed_token_ids === nothing || sequences === nothing || throw(ArgumentError(
        "allowed_token_ids and allowed_token_sequences are mutually exclusive"))
    ids = if allowed_token_ids !== nothing
        allowed_token_ids isa Union{Tuple,AbstractVector} || throw(ArgumentError(
            "allowed_token_ids must be a nonempty vector or tuple of token IDs"))
        _sampling_length(allowed_token_ids, "allowed_token_ids")
        # Restore vocabulary order for tie breaking and inverse-CDF sampling.
        unique!(sort!(Int[_hf_control_token_id(id, vocab_size, "allowed_token_ids entry")
                          for id in allowed_token_ids]))
    end
    bias = if logit_bias !== nothing
        logit_bias isa AbstractDict || throw(ArgumentError(
            "logit_bias must be a dictionary mapping token IDs to score adjustments"))
        entries = Dict{Int,Float32}()
        for (key, value) in logit_bias
            id = _hf_control_token_id(key, vocab_size, "logit_bias key")
            value isa Real && !(value isa Bool) && isfinite(value) && -100 <= value <= 100 ||
                throw(ArgumentError("logit_bias values must be finite real numbers in [-100, 100]"))
            iszero(value) && continue
            adjustment = Float32(value)
            iszero(adjustment) && throw(ArgumentError(
                "nonzero logit_bias values must remain nonzero at Float32 precision"))
            entries[id] = adjustment
        end
        isempty(entries) ? nothing : entries
    end
    scores = ids === nothing && bias === nothing && sequences === nothing ? nothing : Float32[]
    return _HFTokenPolicy(ids, bias, scores, sequences)
end

_hf_token_controls_enabled(policy::_HFTokenPolicy) = policy.scores !== nothing
_hf_vocab_id(::Nothing, i) = i
_hf_vocab_id(ids, i) = ids[i]

# On x86, loading a BF16 scalar can flush subnormals before conversion.
# Widen from storage bits so ranking and trace values match captured logits.
@inline _hf_score_at(values, i) = values[i]
@inline _hf_score_at(values::AbstractVector{Float16}, i) = Float32(values[i])
@inline function _hf_score_at(values::StridedVector{BFloat16}, i)
    bits = reinterpret(UInt16, values)
    return reinterpret(Float32, UInt32(bits[i]) << 16)
end

function _hf_validate_choice_scores(values)
    all(isfinite, values) || throw(ArgumentError("`logits` contains non-finite values"))
    if !(eltype(values) <: Union{Float16,BFloat16,Float32})
        all(x -> isfinite(Float32(x)), values) || throw(ArgumentError(
            "`logits` must remain finite at Float32 generation precision"))
    end
    return nothing
end

function _hf_choice_scores(raw, repetition, policy)
    values = _hf_repetition_scores(raw, repetition)
    if policy === nothing || !_hf_token_controls_enabled(policy)
        return values, nothing
    end
    (; allowed_token_ids, logit_bias, scores) = policy
    if allowed_token_ids === nothing
        # Never write to the original model output. Retain a reusable copy
        # even on the first step, when the history may still be empty.
        # Greedy ranks Float64 inputs at their original precision even when
        # a bias is only applied to an unrelated low-scoring alternative.
        scores = eltype(values) === Float64 ? copy(values) : _sampling_float32!(scores, values)
        for (id, adjustment) in logit_bias
            scores[id] += adjustment
        end
        return scores, nothing
    end

    # A small allowed set must not conceal invalid model scores elsewhere.
    # Full-vocabulary raw log probabilities still use every original entry.
    _hf_validate_choice_scores(values)
    ids = allowed_token_ids
    if eltype(values) === BFloat16 && values isa StridedVector
        map!(i -> _hf_score_at(values, i), resize!(scores, length(ids)), ids)
    elseif logit_bias === nothing
        return view(values, ids), ids
    elseif eltype(values) === Float64
        scores = values[ids]
    else
        _sampling_float32!(scores, view(values, ids))
    end
    if logit_bias !== nothing
        for (i, id) in enumerate(ids)
            adjustment = get(logit_bias, id, 0f0)
            iszero(adjustment) || (scores[i] += adjustment)
        end
    end
    return scores, ids
end
