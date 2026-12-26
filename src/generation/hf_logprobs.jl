using BFloat16s: BFloat16

# Borrow a host column unless a reusable prompt needs an independent snapshot.
# BF16 widening already creates a new array. Read the bits directly to avoid
# flushing subnormals to zero on scalar loads.
function _hf_logprob_context(raw::AbstractVector; snapshot::Bool=false)
    Base.require_one_based_indexing(raw)
    isempty(raw) && throw(ArgumentError("logits must not be empty"))
    values = if eltype(raw) === BFloat16
        map(reinterpret(UInt16, raw)) do bits
            reinterpret(Float32, UInt32(bits) << 16)
        end
    elseif snapshot
        copy(raw)
    else
        raw
    end
    # maximum can reduce StridedVectors in blocks. Match the first maximum
    # chosen by findmax, including the ordering of signed zeros.
    peak = maximum(values)
    best = something(findfirst(isequal(peak), values))
    peak64 = Float64(peak)
    # Keep one unit of mass separate so a very small tail survives log1p.
    # Never add the peak back: at extreme magnitudes this would lose log(2)
    # even for two equally likely tokens.
    tail = sum(eachindex(values)) do i
        value = Float64(@inbounds values[i])
        isfinite(value) || throw(ArgumentError("logits must be finite at Float64 precision"))
        i == best ? 0.0 : exp(value - peak64)
    end
    return (; values, peak=peak64, logmass=log1p(tail))
end

function _hf_token_logprob(ctx, id::Integer)
    return (Float64(ctx.values[id]) - ctx.peak) - ctx.logmass
end
