using BFloat16s: BFloat16
using NNlib: softmax!
using Random: AbstractRNG, rand

const MAX_SAMPLING_VOCAB_SIZE = 1_000_000

function _sampling_length(values, label::AbstractString)
    isempty(values) && throw(ArgumentError("`$label` must not be empty"))
    length(values) <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
        "`$label` exceeds the supported vocabulary limit of $MAX_SAMPLING_VOCAB_SIZE",
    ))
    return length(values)
end

function _sample_categorical(rng::AbstractRNG, probabilities)
    return _sample_categorical(probabilities, rand(rng, Float32))
end

function _sample_categorical(probabilities, uniform::Real)
    uniform isa Bool && throw(ArgumentError("`uniform` must not be Bool"))
    isfinite(uniform) && 0 <= uniform < 1 || throw(ArgumentError(
        "`uniform` must be finite and in [0, 1)",
    ))
    _sampling_length(probabilities, "probabilities")
    all(probability -> isfinite(probability) && probability >= 0, probabilities) ||
        throw(ArgumentError("`probabilities` must be finite and non-negative"))
    total = sum(Float64, probabilities)
    isapprox(total, 1.0; atol=32eps(Float32), rtol=32eps(Float32)) ||
        throw(ArgumentError("`probabilities` must sum to one"))

    # Keep the explicit-uniform path at Float64 precision. Converting a caller's
    # threshold and Float64 probabilities to Float32 can move a boundary by
    # many representable Float64 values and select the wrong token.
    threshold = Float64(uniform) * total
    cumulative = 0.0
    compensation = 0.0
    last_positive = nothing

    for index in eachindex(probabilities)
        probability = Float64(probabilities[index])
        # Neumaier compensation keeps long, highly skewed distributions from
        # losing small positive masses while preserving one linear pass.
        next = cumulative + probability
        compensation += abs(cumulative) >= abs(probability) ?
            (cumulative - next) + probability :
            (probability - next) + cumulative
        cumulative = next
        if probability > 0
            last_positive = index
            threshold < cumulative + compensation && return index
        end
    end

    # Protect against the final cumulative value being 0.99999994 because of
    # floating-point rounding.
    last_positive === nothing && throw(ArgumentError("`probabilities` must contain positive mass"))
    return last_positive
end

# Use the eventual probability buffer for selection scratch. All input scores
# are finite, so -Inf unambiguously marks a discarded candidate.
function _sampling_top_k!(scores, scratch, k::Int)
    k == length(scores) && return
    threshold = k == 1 ? maximum(scores) : partialsort!(copyto!(scratch, scores), k; rev=true)
    remaining = k == 1 ? 1 : k - count(>(threshold), scores)
    for i in eachindex(scores)
        if scores[i] == threshold && remaining > 0
            remaining -= 1
        elseif scores[i] <= threshold
            scores[i] = -Inf
        end
    end
    return
end

function _sampling_top_p!(scores, probabilities, k::Int, p::Float32)
    k == 1 && return
    # Rank only survivors, preserving vocabulary order on exact score ties.
    if k < length(scores)
        ids = findall(isfinite, scores)
        sort!(ids; by=i -> scores[i], rev=true, alg=Base.Sort.MergeSort)
    else
        ids = sortperm(scores; rev=true, alg=Base.Sort.MergeSort)
    end

    # Retain the zero-mass tail. Shortening these arrays changes the reduction
    # trees of softmax and cumsum, which can move a Float32 nucleus boundary.
    # Save just k values so both dense output buffers can double as scratch.
    values = scores[ids]
    k < length(scores) && fill!(scores, -Inf)
    copyto!(scores, values)
    softmax!(probabilities, scores)
    cumsum!(scores, probabilities)
    cutoff = something(findfirst(>=(p), scores), k)
    fill!(scores, -Inf)
    for rank in 1:min(k, cutoff)
        scores[ids[rank]] = values[rank]
    end
    return
end

# LLVM 18/x86 can abort during vectorized BF16 widening, including with
# AVX512-BF16 disabled. Every finite BF16 is exactly the high half of an
# IEEE Float32. Keep non-host arrays on their backend's broadcast path.
_sampling_float32(logits) = Float32.(logits)
@static if Sys.ARCH === :x86_64 && Base.libllvm_version.major == 18
    function _sampling_float32(logits::StridedVector{BFloat16})
        return map(logits) do value
            reinterpret(Float32, UInt32(reinterpret(UInt16, value)) << 16)
        end
    end
end

function _sampling_distribution(
    logits::AbstractVector;
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
)
    _sampling_length(logits, "logits")
    temperature isa Bool && throw(ArgumentError("`temperature` must not be Bool"))
    temperature > 0 || throw(ArgumentError("`temperature` must be positive for sampling"))
    isfinite(temperature) || throw(ArgumentError("`temperature` must be finite"))
    all(isfinite, logits) || throw(ArgumentError("`logits` contains non-finite values"))

    resolved_temperature = Float32(temperature)
    isfinite(resolved_temperature) && resolved_temperature > 0 || throw(ArgumentError(
        "`temperature` must remain finite and positive at Float32 sampling precision",
    ))
    scores = _sampling_float32(logits)
    all(isfinite, scores) || throw(ArgumentError(
        "`logits` must remain finite at Float32 sampling precision",
    ))
    scores ./= resolved_temperature
    if !all(isfinite, scores)
        # Keep the ordinary Float32 path bitwise unchanged. For a finite but
        # very small temperature, unshifted logits can overflow before softmax
        # has a chance to subtract their maximum. Float64 can represent every
        # difference/temperature ratio of finite Float32 inputs; centering also
        # keeps tied maxima at zero rather than turning them into Inf - Inf.
        scores = Float64.(_sampling_float32(logits))
        scores .-= maximum(scores)
        scores ./= Float64(resolved_temperature)
    end
    k = length(scores)
    probabilities = similar(scores)
    if top_k !== nothing
        top_k isa Integer && !(top_k isa Bool) || throw(ArgumentError(
            "`top_k` must be an integer other than Bool, or nothing",
        ))
        top_k > 0 || throw(ArgumentError("`top_k` must be positive"))
        top_k <= typemax(Int) || throw(ArgumentError("`top_k` is too large"))
        k = min(Int(top_k), length(scores))
        _sampling_top_k!(scores, probabilities, k)
    end

    if top_p !== nothing
        top_p isa Real && !(top_p isa Bool) || throw(ArgumentError(
            "`top_p` must be a real number other than Bool, or nothing",
        ))
        isfinite(top_p) && 0 < top_p <= 1 || throw(ArgumentError(
            "`top_p` must be finite and in (0, 1]",
        ))
        resolved_top_p = Float32(top_p)
        isfinite(resolved_top_p) && 0 < resolved_top_p <= 1 || throw(ArgumentError(
            "`top_p` must remain finite and positive at Float32 sampling precision",
        ))
        # At p=1 every top-k candidate remains eligible. A rounded Float32
        # cumulative sum may reach one before small positive tail masses.
        if resolved_top_p < 1.0f0
            _sampling_top_p!(scores, probabilities, k, resolved_top_p)
        end
    end

    if k == 1
        # A singleton has unit mass even on the Float64 temperature fallback.
        fill!(probabilities, 0)
        probabilities[findfirst(isfinite, scores)] = 1
        return scores, probabilities
    end
    softmax!(probabilities, scores)
    all(isfinite, probabilities) || throw(ArgumentError(
        "sampling filters removed every candidate token",
    ))
    return scores, probabilities
end

function _sample_token(
    logits::AbstractVector,
    rng::AbstractRNG;
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    sample_uniform=nothing,
)
    _sampling_length(logits, "logits")
    temperature isa Bool && throw(ArgumentError("`temperature` must not be Bool"))
    temperature >= 0 || throw(ArgumentError("`temperature` must be non-negative"))
    if temperature == 0
        all(isfinite, logits) || throw(ArgumentError("`logits` contains non-finite values"))
        return argmax(logits)
    end

    _, probabilities = _sampling_distribution(logits; temperature, top_k, top_p)
    return sample_uniform === nothing ?
        _sample_categorical(rng, probabilities) :
        _sample_categorical(probabilities, sample_uniform)
end
