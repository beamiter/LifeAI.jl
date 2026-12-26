using ChainRulesCore: ignore_derivatives
using MLDataDevices: cpu_device, get_device

"""
    diffusion_timestep_embedding(t, width, x; max_period=10_000)

Sinusoidal diffusion conditioning for a floating-point HWCB batch `x`.
Pass one positive integer timestep for the batch or a vector containing
one per example. Rows are cosines followed by sines, with a trailing zero
for odd widths. The result has shape `(width, batch)` on the input device.
The first diffusion step is 1, and is used directly as the phase multiplier.
"""
function diffusion_timestep_embedding(t, width::Integer, x::AbstractArray; max_period=10_000)
    # Timesteps are discrete. The image provides only shape, type and device.
    return ignore_derivatives() do
        ndims(x) == 4 || throw(DimensionMismatch("expected a HWCB image batch"))
        isempty(x) && throw(ArgumentError("diffusion batches must be nonempty"))
        eltype(x) <: AbstractFloat && isconcretetype(eltype(x)) ||
            throw(ArgumentError("expected images of a concrete floating-point type"))
        !(width isa Bool) && 2 <= width <= typemax(Int) ||
            throw(ArgumentError("embedding width must be at least 2"))
        max_period isa Real && !(max_period isa Bool) && 1 < max_period < Inf ||
            throw(ArgumentError("max_period must be finite and greater than one"))
        batch = size(x, 4)
        valid_time(v) = v isa Integer && !(v isa Bool) && 1 <= v <= typemax(Int)
        ids = if t isa AbstractVector
            length(t) == batch || throw(DimensionMismatch("expected one timestep per image"))
            host = cpu_device()(t)
            all(valid_time, host) || throw(ArgumentError("timesteps must be positive integers"))
            host
        else
            valid_time(t) || throw(ArgumentError("expected a positive timestep or a vector of timesteps"))
            fill(t, batch)
        end
        T = promote_type(Float32, eltype(x))
        period = T(max_period)
        isfinite(period) && period > 1 || throw(ArgumentError("invalid period at embedding precision"))
        half = Int(width) ÷ 2
        frequencies = exp.((-log(period) / half) .* T.(0:half-1))
        times = T.(ids)
        phases = frequencies .* reshape(times, 1, batch)
        embedding = vcat(cos.(phases), sin.(phases))
        padded = isodd(width) ? vcat(embedding, zeros(T, 1, batch)) : embedding
        return get_device(x)(eltype(x).(padded))
    end
end
