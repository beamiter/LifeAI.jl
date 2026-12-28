using BFloat16s: BFloat16
using NNlib: softmax!
using Random: AbstractRNG, rand

const MAX_SAMPLING_VOCAB_SIZE = 1_000_000

function _sampling_length(values, label::AbstractString)
    isempty(values) && throw(ArgumentError("`$label` must not be empty"))
    n = length(values)
    # A very large nonempty UnitRange can have a wrapped length.
    1 <= n <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
        "`$label` exceeds the supported vocabulary limit of $MAX_SAMPLING_VOCAB_SIZE",
    ))
    return n
end

function _sample_categorical(rng::AbstractRNG, probabilities)
    return _sample_categorical(probabilities, rand(rng, Float32))
end

_sampling_unit_mass(total) = isapprox(total, 1.0; atol=32eps(Float32), rtol=32eps(Float32))

function _sampling_check_uniform(uniform::Real)
    uniform isa Bool && throw(ArgumentError("`uniform` must not be Bool"))
    isfinite(uniform) && 0 <= uniform < 1 || throw(ArgumentError(
        "`uniform` must be finite and in [0, 1)",
    ))
end

function _sample_categorical(probabilities, uniform::Real)
    _sampling_check_uniform(uniform)
    _sampling_length(probabilities, "probabilities")
    all(probability -> isfinite(probability) && probability >= 0, probabilities) ||
        throw(ArgumentError("`probabilities` must be finite and non-negative"))
    return _sampling_draw(probabilities, uniform, eachindex(probabilities), sum(Float64, probabilities))
end

# Only for the freshly prepared softmax. The filter already measured its
# mass and guarantees zero outside ids. Workspace IDs can be Int32.
@inline function _sample_prepared(prepared, uniform::Real)::Int
    _sampling_check_uniform(uniform)
    return Int(_sampling_draw(prepared.probabilities, uniform, prepared.ids, prepared.total))
end

function _sampling_draw(probabilities, uniform, ids, total)
    _sampling_unit_mass(total) ||
        throw(ArgumentError("`probabilities` must sum to one"))

    # Keep the explicit-uniform path at Float64 precision. Converting a caller's
    # threshold and Float64 probabilities to Float32 can move a boundary by
    # many representable Float64 values and select the wrong token.
    threshold = Float64(uniform) * total
    cumulative = 0.0
    compensation = 0.0
    last_positive = nothing

    for index in ids
        probability = Float64(probabilities[index])
        iszero(probability) && continue
        # Neumaier compensation keeps long, highly skewed distributions from
        # losing small positive masses while preserving one linear pass.
        next = cumulative + probability
        compensation += abs(cumulative) >= abs(probability) ?
            (cumulative - next) + probability :
            (probability - next) + cumulative
        cumulative = next
        last_positive = index
        threshold < cumulative + compensation && return index
    end

    # Protect against the final cumulative value being 0.99999994 because of
    # floating-point rounding.
    last_positive === nothing && throw(ArgumentError("`probabilities` must contain positive mass"))
    return last_positive
end

# The high 12 bits of each Float32 include the sign and exponent. Within
# each sign, their unsigned order follows magnitude. Use the probability
# buffer first for counts, then for the original scores in one bucket.
@inline _sampling_bucket(x::Float32) = Int(reinterpret(UInt32, x) >> 20) + 1

# A histogram adds work without narrowing the search if all scores
# share the leading bits. Probe eight evenly spaced scores first.
@inline function _sampling_buckets_vary(scores)
    bucket = _sampling_bucket(first(scores))
    @inbounds for i in 1:7
        j = 1 + i * (length(scores) - 1) ÷ 7
        _sampling_bucket(scores[j]) == bucket || return true
    end
    return false
end

function _sampling_bucket_cutoff!(scores::Vector{Float32}, scratch::Vector{Float32}, k::Int)
    @assert length(scratch) >= length(scores)
    counts = reinterpret(Int32, scratch)
    fill!(view(counts, 1:4096), 0)
    @inbounds for x in scores
        counts[_sampling_bucket(x)] += Int32(1)
    end

    # Positives from largest to smallest, then negatives from smallest
    # magnitude to largest (including the -Inf suppression sentinel).
    rank = k
    bucket = 2048
    while bucket > 0 && rank > counts[bucket]
        rank -= counts[bucket]
        bucket -= 1
    end
    if bucket == 0
        bucket = 2049
        while rank > counts[bucket]
            rank -= counts[bucket]
            bucket += 1
        end
    end

    # The counts are dead. A nonmatching score can temporarily occupy
    # the next slot, avoiding an unpredictable branch during compaction.
    used = 0
    @inbounds for x in scores
        scratch[used + 1] = x
        used += _sampling_bucket(x) == bucket
    end
    pool = view(scratch, 1:used)
    threshold = if used <= 2048
        sort!(pool; alg=PartialQuickSort(rank), lt=(>))
        pool[rank]
    elseif all(==(first(pool)), pool)
        first(pool)
    else
        partialsort!(pool, rank; rev=true)
    end
    # Signed zeros fall in two buckets but tie numerically for top-k.
    iszero(threshold) && return threshold, k - count(>(threshold), scores)
    return threshold, rank - count(>(threshold), pool)
end

# Return the cutoff and how many equal scores to keep in vocabulary order.
# Masked scores can be -Inf. Use numeric comparison so +0 and -0 tie.
function _sampling_top_k_cutoff!(scores, scratch, k)
    k == 1 && return maximum(scores), 1

    # In the sparse regime, compact batches of challengers in the existing
    # probability buffer. Limit accepted challengers on adversarial inputs.
    n = length(scores)
    budget = n ÷ min(16, k)
    # Allow a few 4k batches on medium vocabularies for small k. Larger
    # prefixes cost more to reorder, so keep their original budget.
    if scores isa Vector && scratch isa Vector && (budget >= 16k || (k <= 64 && n >= 80k))
        budget = max(budget, 16k)
        top = view(scratch, 1:k)
        # For scores rising to a peak then falling, move a k-wide window
        # toward the larger endpoint. Other inputs can yield any window.
        lo, hi = 1, n - k + 1
        @inbounds while lo < hi
            mid = (lo + hi) ÷ 2
            if scores[mid] < scores[mid + k]
                lo = mid + 1
            else
                hi = mid
            end
        end
        # Any k scores give a lower bound on the kth largest. Raising the
        # tail seeds to that bound skips low candidates without changing
        # the cutoff or the count strictly above it. Resolve ties on scores.
        bound = minimum(view(scores, lo:(lo + k - 1)))
        @inbounds for j in 1:k
            top[j] = max(bound, scores[n - k + j])
        end
        threshold = minimum(top)
        used = k
        pending = 0
        @inbounds for i in 1:(n - k)
            value = scores[i]
            value > threshold || continue
            budget -= 1
            if budget == 0
                pending = i
                break
            end
            used += 1
            scratch[used] = value
            if used == 4k
                # Request the entire retained prefix, not just its kth element.
                sort!(view(scratch, 1:used); alg=PartialQuickSort(1:k), lt=(>))
                threshold = scratch[k]
                used = k
            end
        end
        sort!(view(scratch, 1:used); alg=PartialQuickSort(1:k), lt=(>))
        pending == 0 && return top[k], count(==(top[k]), top)
        # The shortlist already represents the scanned prefix and tail.
        # Only the unprocessed middle can still displace its entries.
        unseen = n - k - pending + 1
        copyto!(scratch, k + 1, scores, pending, unseen)
        candidates = view(scratch, 1:(k + unseen))
    elseif scores isa Vector{Float32} && scratch isa Vector{Float32} &&
            n >= 4096 && 8k <= n && _sampling_buckets_vary(scores)
        return _sampling_bucket_cutoff!(scores, scratch, k)
    else
        candidates = copyto!(scratch, scores)
    end

    # Use in-place selection only on a small, compacted pool. Only the kth
    # value is specified by PartialQuickSort(k), so count strict winners
    # across the entire pool. Keep Base's bracketed selection when still
    # searching the full vocabulary or when a large tail remains.
    threshold = if length(candidates) < n && length(candidates) <= 8192
        sort!(candidates; alg=PartialQuickSort(k), lt=(>))
        candidates[k]
    else
        partialsort!(candidates, k; rev=true)
    end
    return threshold, k - count(>(threshold), candidates)
end

function _sampling_top_k!(scores, scratch, k::Int)
    k == length(scores) && return
    threshold, remaining = _sampling_top_k_cutoff!(scores, scratch, k)
    # Resolve ties once in vocabulary order so the masking pass can vectorize.
    cutoff = firstindex(scores)
    for i in eachindex(scores)
        scores[i] == threshold || continue
        remaining -= 1
        if remaining == 0
            cutoff = i
            break
        end
    end
    @inbounds for i in eachindex(scores)
        value = scores[i]
        keep = (value > threshold) | ((value == threshold) & (i <= cutoff))
        scores[i] = ifelse(keep, value, oftype(value, -Inf))
    end
    return
end

# Request-local scratch for sequential host draws. Never return these
# buffers in a trace or store them on a model or a reusable KV cache.
struct _SamplingWorkspace
    scores::Vector{Float32}
    probabilities::Vector{Float32}
    ids::Vector{Int32} # One-based host IDs fit under MAX_SAMPLING_VOCAB_SIZE.
    ranked::Vector{Float32}
    scratch::Vector{Float32}
end

_SamplingWorkspace() = _SamplingWorkspace(Float32[], Float32[], Int32[], Float32[], Float32[])

# Match NNlib's host softmax with dims=1: compute exponentials only on
# candidates but keep zeros at all other positions for the full-length sum!.
# The one-element reduction buffer is disjoint from both input and output.
function _sampling_sparse_softmax!(probabilities, values, ids, mass)
    peak = maximum(values)
    fill!(probabilities, 0)
    @inbounds for i in eachindex(values)
        isfinite(values[i]) || continue
        probabilities[ids[i]] = @fastmath exp(values[i] - peak)
    end
    total = only(sum!(mass, probabilities))
    @inbounds for i in ids
        probabilities[i] /= total
    end
    return
end

_sampling_sparse(probabilities, k) = probabilities isa Vector && 8k <= length(probabilities)

function _sampling_nucleus!(values, ranked, probabilities, cumulative, p, min_p)
    # Only the ordered scores affect the nucleus boundary. Equal scores can
    # trade places in this copy because IDs are resolved on the original values.
    sort!(copyto!(ranked, values); rev=true, alg=Base.Sort.QuickSort)
    k = length(ranked)
    n = length(probabilities)
    if k == n
        softmax!(probabilities, ranked)
    elseif _sampling_sparse(probabilities, k)
        _sampling_sparse_softmax!(probabilities, ranked, 1:k, view(cumulative, 1:1))
        # Julia 1.12's pairwise cumsum seeds the first element, then splits
        # the remaining n-1 at floor((n-1)/2). Keep an entire left subtree
        # containing all k candidates. Truncating directly to k could change
        # rounding at the nucleus boundary. Within a leaf the sum is serial.
        while n > k
            left = 1 + (n - 1) ÷ 2
            left < k && break
            n = left
        end
    else
        # Preserve the full zero-mass tail. Shorter softmax and cumsum
        # reductions can move a Float32 cutoff by a token.
        fill!(cumulative, -Inf)
        copyto!(cumulative, ranked)
        softmax!(probabilities, cumulative)
    end
    cdf = n == length(probabilities) ? cumsum!(cumulative, probabilities) :
        cumsum!(view(cumulative, 1:n), view(probabilities, 1:n))
    cutoff = min(k, something(findfirst(>=(p), cdf), k))
    # Match descending sortperm: +0 precedes -0, and exact ties keep the
    # earliest vocabulary IDs. Top-k deliberately uses numeric ties instead.
    threshold = ranked[cutoff]
    remaining = cutoff - searchsortedfirst(ranked, threshold, Base.Order.Reverse) + 1
    @inbounds for i in eachindex(values)
        if isless(values[i], threshold)
            values[i] = -Inf
        elseif isequal(values[i], threshold)
            remaining -= 1
            remaining < 0 && (values[i] = -Inf)
        end
    end
    if min_p !== nothing && min_p > 0
        _sampling_min_p!(values, min_p)
    end
    return
end

function _sampling_filtered_softmax!(scores, probabilities, k::Int, p::Float32, min_p, workspace)
    sparse = _sampling_sparse(probabilities, k)
    # At p=1 skip the nucleus. A rounded Float32 cumulative sum may reach one
    # before small positive tail masses. Sparse top-k still benefits from
    # exponentiating only the retained candidates.
    if p == 1f0 && !sparse
        _sampling_top_k!(scores, probabilities, k)
        if min_p !== nothing && min_p > 0
            _sampling_min_p!(scores, min_p)
        end
        softmax!(probabilities, scores)
        return eachindex(probabilities)
    end
    nranked = p == 1f0 ? 1 : k
    ranked = workspace === nothing ? similar(scores, nranked) : resize!(workspace.ranked, nranked)
    scratch = workspace === nothing ? similar(scores, k) : resize!(workspace.scratch, k)
    if k == length(scores)
        # The original scores are already in vocabulary order. No IDs needed.
        _sampling_nucleus!(scores, ranked, probabilities, scratch, p, min_p)
        softmax!(probabilities, scores)
        return eachindex(probabilities)
    end
    # Gather the top-k scores directly in vocabulary order, including only
    # the required number of ties. This frees the score buffer for the CDF.
    ids = workspace === nothing ? Vector{Int}(undef, k) : resize!(workspace.ids, k)
    threshold, remaining = _sampling_top_k_cutoff!(scores, probabilities, k)
    count = 0
    for i in eachindex(scores)
        score = scores[i]
        if score > threshold || (score == threshold && remaining > 0)
            remaining -= (score == threshold)
            count += 1
            ids[count] = i
            scratch[count] = score
        end
    end
    @assert count == k
    if p < 1f0
        _sampling_nucleus!(scratch, ranked, probabilities, scores, p, min_p)
    elseif min_p !== nothing && min_p > 0
        _sampling_min_p!(scratch, min_p)
    end
    fill!(scores, -Inf)
    for i in eachindex(ids)
        scores[ids[i]] = scratch[i]
    end
    if sparse
        _sampling_sparse_softmax!(probabilities, scratch, ids, view(ranked, 1:1))
        return ids
    else
        softmax!(probabilities, scores)
        return eachindex(probabilities)
    end
end

# LLVM 18/x86 can abort during vectorized BF16 widening, including with
# AVX512-BF16 disabled. Every finite BF16 is exactly the high half of an
# IEEE Float32. Keep non-host arrays on their backend's broadcast path.
_sampling_float32(logits) = Float32.(logits)
_sampling_float32!(dest, logits) = map!(Float32, resize!(dest, length(logits)), logits)
_sampling_float32!(dest, logits::StridedVector{Float32}) =
    copyto!(resize!(dest, length(logits)), logits)
@static if Sys.ARCH === :x86_64 && Base.libllvm_version.major == 18
    _sampling_float32(logits::StridedVector{BFloat16}) = _sampling_float32!(Float32[], logits)
    function _sampling_float32!(dest, logits::StridedVector{BFloat16})
        # Reinterpret the storage before indexing. At -O0 even loading a
        # scalar BF16 can flush a subnormal to signed zero on x86.
        return map!(resize!(dest, length(logits)), reinterpret(UInt16, logits)) do bits
            reinterpret(Float32, UInt32(bits) << 16)
        end
    end
end

function _sampling_min_p(value)
    value === nothing && return nothing
    value isa Real && !(value isa Bool) && isfinite(value) && 0 <= value <= 1 ||
        throw(ArgumentError("min_p must be a finite real number in [0, 1]"))
    resolved = Float32(value)
    value > 0 && iszero(resolved) && throw(ArgumentError(
        "positive min_p must remain positive at Float32 sampling precision",
    ))
    return resolved
end

function _sampling_min_p!(scores, min_p::Float32)
    # p(i) / max(p) = exp(score(i) - peak). Compare centered scores to
    # avoid a second softmax, underflow in the tail and loss of precision
    # from adding a small negative cutoff to a large peak.
    peak = Float64(maximum(scores))
    cutoff = log(Float64(min_p))
    for i in eachindex(scores)
        if Float64(scores[i]) - peak < cutoff
            scores[i] = -Inf
        end
    end
    return
end

function _sampling_options(temperature, top_k, top_p, min_p)
    temperature isa Bool && throw(ArgumentError("`temperature` must not be Bool"))
    min_p = _sampling_min_p(min_p)
    temperature > 0 || throw(ArgumentError("`temperature` must be positive for sampling"))
    isfinite(temperature) || throw(ArgumentError("`temperature` must be finite"))

    resolved_temperature = Float32(temperature)
    isfinite(resolved_temperature) && resolved_temperature > 0 || throw(ArgumentError(
        "`temperature` must remain finite and positive at Float32 sampling precision",
    ))
    if top_k !== nothing
        top_k isa Integer && !(top_k isa Bool) || throw(ArgumentError(
            "`top_k` must be an integer other than Bool, or nothing",
        ))
        top_k > 0 || throw(ArgumentError("`top_k` must be positive"))
        top_k <= typemax(Int) || throw(ArgumentError("`top_k` is too large"))
        top_k = Int(top_k)
    end

    resolved_top_p = 1f0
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
    end

    return (; temperature=resolved_temperature, top_k, top_p=resolved_top_p, min_p)
end

# Suppression is a hard constraint on a private score buffer. Validate the
# original logits as usual, then mask before ranking or applying any cutoff.
function _sampling_mask!(scores, suppressed)
    for id in suppressed
        scores[id] = -Inf
    end
    return scores
end

# Fuse copying, temperature scaling and validation for the usual host input.
# Only an exceptional result needs another pass to distinguish an invalid
# logit from a finite score that overflowed during division.
function _sampling_scores(logits::StridedVector{Float32}, temperature, workspace, suppressed)
    scores = workspace === nothing ? similar(logits) :
        resize!(workspace.scores, length(logits))
    valid = true
    @inbounds @simd for i in eachindex(scores, logits)
        value = logits[i] / temperature
        scores[i] = value
        valid &= isfinite(value)
    end
    valid && return _sampling_mask!(scores, suppressed)
    all(isfinite, logits) || throw(ArgumentError("`logits` contains non-finite values"))
    return _sampling_overflow_scores(logits, temperature, suppressed, scores)
end

function _sampling_scores(logits, temperature, workspace, suppressed)
    all(isfinite, logits) || throw(ArgumentError("`logits` contains non-finite values"))
    scores = workspace === nothing ? _sampling_float32(logits) :
        _sampling_float32!(workspace.scores, logits)
    all(isfinite, scores) || throw(ArgumentError(
        "`logits` must remain finite at Float32 sampling precision",
    ))
    scores ./= temperature
    all(isfinite, scores) && return _sampling_mask!(scores, suppressed)
    return _sampling_overflow_scores(logits, temperature, suppressed, scores)
end

function _sampling_overflow_scores(logits, temperature, suppressed, scaled)
    # Original logits and their Float32 conversion have already passed
    # validation. Only overflow on an eligible ID may change the precision
    # of the draw, since widening can break a tie after Float32 scaling.
    if !isempty(suppressed) && all(i -> isfinite(scaled[i]) || i in suppressed, eachindex(scaled))
        return _sampling_mask!(scaled, suppressed)
    end
    # A tiny temperature can overflow before softmax subtracts the maximum.
    # Center in Float64 to keep all differences finite and tied maxima at zero.
    scores = Float64.(_sampling_float32(logits))
    # A suppressed extreme must not erase differences among the allowed IDs.
    _sampling_mask!(scores, suppressed)
    scores .-= maximum(scores)
    scores ./= Float64(temperature)
    return scores
end

# Top-k uses numeric equality, including -0 before +0. The selected
# score's sign must be preserved even if maximum returned +0.
_sampling_singleton_id(scores) = findfirst(==(maximum(scores)), scores)

function _sampling_singleton!(scores, probabilities)
    id = _sampling_singleton_id(scores)
    best = scores[id]
    fill!(scores, -Inf)
    scores[id] = best
    fill!(probabilities, 0)
    probabilities[id] = 1
    return id:id
end

function _sampling_distribution(
    logits::AbstractVector;
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    workspace=nothing,
)
    options = _sampling_options(temperature, top_k, top_p, min_p)
    return _sampling_distribution(logits, options, workspace)
end

function _sampling_distribution(logits, options, workspace, suppressed=())
    prepared = _sampling_prepare(logits, options, workspace, suppressed)
    return prepared.scores, prepared.probabilities
end

@inline function _sampling_prepare(logits, options, workspace, suppressed=())
    _sampling_length(logits, "logits")
    scores = _sampling_scores(logits, options.temperature, workspace, suppressed)
    return _sampling_finalize(scores, options, workspace)
end

@inline function _sampling_finalize(scores, options, workspace)
    (; top_k, top_p, min_p) = options
    # Keep the rare Float64 fallback separate from request-local Float32 scratch.
    eltype(scores) === Float32 || (workspace = nothing)
    probabilities = workspace === nothing ? similar(scores) :
        resize!(workspace.probabilities, length(scores))
    k = top_k === nothing ? length(scores) : min(top_k, length(scores))
    if k == 1
        ids = _sampling_singleton!(scores, probabilities)
        return (; scores, probabilities, ids, total=1.0)
    end
    ids = _sampling_filtered_softmax!(scores, probabilities, k, top_p, min_p, workspace)
    # Keep the original full-vector reduction order even for sparse draws.
    # Summing compacted masses instead can move an explicit Float64 boundary.
    total = sum(Float64, probabilities)
    isfinite(total) && total > 0 || throw(ArgumentError(
        "sampling filters removed every candidate token",
    ))
    # A long tail of near-equal small masses can accumulate enough Float32
    # rounding error to fail the categorical check. Correct only those draws
    # so ordinary probabilities and explicit-uniform replay stay unchanged.
    if !_sampling_unit_mass(total)
        probabilities ./= total
        total = sum(Float64, probabilities)
    end
    return (; scores, probabilities, ids, total)
end

# Validate before prefill and keep scratch local to a single generation.
# Greedy decoding never allocates a sampling workspace or consumes the RNG.
function _sampling_request(temperature, top_k, top_p, min_p; reuse=true)
    temperature isa Bool && throw(ArgumentError("`temperature` must not be Bool"))
    temperature >= 0 || throw(ArgumentError("`temperature` must be non-negative"))
    temperature == 0 && return nothing
    options = _sampling_options(temperature, top_k, top_p, min_p)
    return (; options, workspace=reuse ? _SamplingWorkspace() : nothing)
end

function _sample_token(
    logits::AbstractVector,
    rng::AbstractRNG;
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    sample_uniform=nothing,
)
    request = _sampling_request(temperature, top_k, top_p, min_p; reuse=false)
    return _sample_token(logits, rng, request, sample_uniform)
end

function _sampling_greedy_id(logits)
    all(isfinite, logits) || throw(ArgumentError("`logits` contains non-finite values"))
    return argmax(logits)
end

# Separating the value reduction from the first-index search lets the CPU
# vectorize the scan without relaxing finite checks or changing precision.
function _sampling_greedy_id(logits::StridedVector{<:Union{Float32,Float64}})
    valid = true
    @inbounds @simd for i in eachindex(logits)
        valid &= isfinite(logits[i])
    end
    valid || throw(ArgumentError("`logits` contains non-finite values"))
    peak = maximum(logits)
    # Greedy argmax orders +0 ahead of -0, unlike numeric top-k ties.
    iszero(peak) && return argmax(logits)
    return findfirst(==(peak), logits)
end

function _sample_token(logits, rng, request, sample_uniform=nothing, suppressed=())
    if request === nothing
        _sampling_length(logits, "logits")
        best = _sampling_greedy_id(logits)
        best in suppressed || return best
        return argmax(i -> logits[i], (i for i in eachindex(logits) if i ∉ suppressed))
    end

    _sampling_length(logits, "logits")
    scores = _sampling_scores(logits, request.options.temperature, request.workspace, suppressed)
    if request.options.top_k === 1
        # Rank scaled scores, since rounding and overflow can affect ties.
        # The only survivor has unit mass. Keep exactly one draw or validate
        # the supplied uniform, without building a vocabulary-sized distribution.
        id = _sampling_singleton_id(scores)
        _sample_categorical((1f0,), sample_uniform === nothing ? rand(rng, Float32) : sample_uniform)
        return id
    end

    return _sample_scaled(scores, request, rng, sample_uniform)
end

# Specialize after scaling has chosen Float32 or the Float64 overflow path.
# Keeping preparation and the draw together avoids boxing the workspace,
# candidate IDs and mass on each token.
function _sample_scaled(scores, request, rng, sample_uniform)
    prepared = _sampling_finalize(scores, request.options, request.workspace)
    return _sample_prepared(prepared, sample_uniform === nothing ? rand(rng, Float32) : sample_uniform)::Int
end
