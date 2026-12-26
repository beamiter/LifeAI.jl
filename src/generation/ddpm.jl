using ChainRulesCore: ignore_derivatives
using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, rand, randn
using Statistics: mean

function _ddpm_tensor(x)
    x isa AbstractArray{<:AbstractFloat} && isconcretetype(eltype(x)) ||
        throw(ArgumentError("expected a floating-point tensor"))
    ndims(x) > 0 && !isempty(x) || throw(ArgumentError("diffusion tensors must be nonempty"))
    Base.require_one_based_indexing(x)
    return nothing
end

function _ddpm_match(x, y)
    _ddpm_tensor(y)
    _diffusion_matching_axes(x, y)
    eltype(x) === eltype(y) || throw(ArgumentError("diffusion tensors must have the same dtype"))
    return nothing
end

function _ddpm_prediction_type(kind)
    kind === :epsilon || kind === :velocity || kind === :sample ||
        throw(ArgumentError("prediction_type must be :epsilon, :velocity or :sample"))
    return kind
end

function _ddpm_time(schedule, t)
    t isa Integer || throw(ArgumentError("timesteps must be integers"))
    return _diffusion_timestep(schedule, t)
end

function _ddpm_coefficients(schedule, x, times)
    if times isa Integer
        return diffusion_coefficients(schedule, times)
    end
    times isa AbstractVector || throw(ArgumentError("expected a timestep or timestep vector"))
    batch = size(x, ndims(x))
    length(times) == batch || throw(DimensionMismatch("expected $batch timesteps"))
    coeffs = map(cpu_device()(times)) do t
        diffusion_coefficients(schedule, _ddpm_time(schedule, t))
    end
    device = get_device(x)
    shape = (ntuple(_ -> 1, ndims(x) - 1)..., batch)
    return (; signal=reshape(device(map(c -> c.signal, coeffs)), shape),
            noise=reshape(device(map(c -> c.noise, coeffs)), shape))
end

# A higher precision schedule may promote scalar computations. Keep the
# denoiser input dtype fixed between successive sampling steps.
_ddpm_like(x, y) = eltype(x) === eltype(y) ? y : eltype(x).(y)

"""
    ddpm_training_batch(schedule, clean, noise, timesteps; prediction_type=:epsilon)
    ddpm_training_batch(rng, schedule, clean; prediction_type=:epsilon)

Construct a reproducible noisy batch and denoising target.
`clean` and `noise` are matching float tensors with batch last. Supply a
one-based integer timestep for the whole batch or a vector with one integer
per example. The RNG overload draws independent uniform timesteps followed
by standard normal noise, both on the host, and transfers noise as needed.
Returns `(; noisy, target, timesteps, noise)`. The target is the noise
(`:epsilon`), clean tensor (`:sample`), or diffusion velocity (`:velocity`).
The first two target types borrow the input arrays.
"""
function ddpm_training_batch(schedule::DiffusionSchedule, clean, noise, timesteps;
                             prediction_type=:epsilon)
    _ddpm_tensor(clean)
    _ddpm_match(clean, noise)
    _ddpm_prediction_type(prediction_type)
    c = ignore_derivatives(() -> _ddpm_coefficients(schedule, clean, timesteps))
    noisy = _ddpm_like(clean, c.signal .* clean .+ c.noise .* noise)
    target = if prediction_type === :velocity
        _ddpm_like(clean, c.signal .* noise .- c.noise .* clean)
    else
        prediction_type === :epsilon ? noise : clean
    end
    return (; noisy, target, timesteps, noise)
end

function ddpm_training_batch(rng::AbstractRNG, schedule::DiffusionSchedule, clean;
                             prediction_type=:epsilon)
    _ddpm_tensor(clean)
    _ddpm_prediction_type(prediction_type)
    validate_diffusion_schedule(schedule)
    timesteps, noise = ignore_derivatives() do
        times = rand(rng, 1:length(schedule.betas), size(clean, ndims(clean)))
        draws = get_device(clean)(randn(rng, eltype(clean), size(clean)))
        (times, draws)
    end
    return ddpm_training_batch(schedule, clean, noise, timesteps; prediction_type)
end

"""
    ddpm_loss(prediction, target; weights=nothing, reduction=:mean)

Mean squared error per example, optionally multiplied by a finite,
nonnegative weight per example. Reduce the weighted errors by averaging
over batch size (`:mean`), summing (`:sum`), or returning a vector (`:none`).
Compute differences and reductions in at least Float32 precision.
"""
function ddpm_loss(prediction, target; weights=nothing, reduction=:mean)
    _ddpm_tensor(prediction)
    _ddpm_match(prediction, target)
    batch = size(target, ndims(target))
    T = promote_type(Float32, eltype(prediction))
    errors = reshape(T.(prediction) .- T.(target), :, batch)
    weights === nothing && reduction === :mean && return mean(abs2, errors)
    losses = vec(mean(abs2, errors; dims=1))
    if weights !== nothing
        weights isa AbstractVector{<:Real} ||
            throw(ArgumentError("weights must be a real vector"))
        length(weights) == batch || throw(DimensionMismatch("expected $batch weights"))
        all(w -> !(w isa Bool) && isfinite(w) && w >= 0, weights) ||
            throw(ArgumentError("weights must be finite and nonnegative"))
        w = get_device(losses)(eltype(losses).(weights))
        all(isfinite, w) || throw(ArgumentError("weights overflow the loss dtype"))
        losses = losses .* w
    end
    reduction === :none && return losses
    reduction === :sum && return sum(losses)
    reduction === :mean && return mean(losses)
    throw(ArgumentError("reduction must be :mean, :sum or :none"))
end

function _ddpm_clean(schedule, noisy, prediction, t, kind, clip)
    _ddpm_match(noisy, prediction)
    clean = if kind === :epsilon
        diffusion_sample_from_epsilon(schedule, noisy, prediction, t)
    elseif kind === :velocity
        diffusion_sample_from_velocity(schedule, noisy, prediction, t)
    else
        # A direct clean prediction bypasses the parameterization helpers.
        _diffusion_local_values(schedule, t)
        prediction
    end
    return clip ? clamp.(clean, -one(eltype(clean)), one(eltype(clean))) : clean
end

function _ddpm_posterior(schedule, noisy, clean, noise, t)
    coefficients = diffusion_posterior_mean_coefficients(schedule, t)
    sigma = sqrt(diffusion_posterior_variance(schedule, t))
    return _ddpm_like(noisy, coefficients.sample .* clean .+
                             coefficients.noisy .* noisy .+ sigma .* noise)
end

"""
    ddpm_step(schedule, noisy, prediction, noise, timestep;
              prediction_type=:epsilon, clip_sample=false)

Advance one adjacent DDPM step with fixed posterior variance and explicit
standard-normal noise. At timestep one, return the predicted clean sample
exactly, allowing `noise=nothing`. Set `clip_sample=true` to clamp the clean
estimate to [-1, 1] before computing the posterior.
"""
function ddpm_step(schedule::DiffusionSchedule, noisy, prediction, noise, timestep;
                   prediction_type=:epsilon, clip_sample::Bool=false)
    _ddpm_tensor(noisy)
    kind = _ddpm_prediction_type(prediction_type)
    t = _ddpm_time(schedule, timestep)
    clean = _ddpm_clean(schedule, noisy, prediction, t, kind, clip_sample)
    if t == 1
        noise === nothing || _ddpm_match(noisy, noise)
        return _ddpm_like(noisy, clean)
    end
    _ddpm_match(noisy, noise)
    return _ddpm_posterior(schedule, noisy, clean, noise, t)
end

function _ddpm_preflight(schedule, initial, kind)
    _ddpm_prediction_type(kind)
    _ddpm_tensor(initial)
    validate_diffusion_schedule(schedule)
    return copy(initial)
end

"""
    ddpm_sample(rng, schedule, denoise, initial_noise;
                prediction_type=:epsilon, clip_sample=false)

Run the complete reverse chain from a copy of `initial_noise`.
`denoise(x, t::Int)` must return a matching prediction tensor without
modifying `x`. The caller controls model state, initial noise and RNG.
Draw one independent normal tensor at each step except the last.
"""
function ddpm_sample(rng::AbstractRNG, schedule::DiffusionSchedule, denoise, initial_noise;
                     prediction_type=:epsilon, clip_sample::Bool=false)
    x = _ddpm_preflight(schedule, initial_noise, prediction_type)
    device = get_device(x)
    for t in length(schedule.betas):-1:1
        clean = _ddpm_clean(schedule, x, denoise(x, t), t, prediction_type, clip_sample)
        t == 1 && return _ddpm_like(x, clean)
        noise = device(randn(rng, eltype(x), size(x)))
        x = _ddpm_posterior(schedule, x, clean, noise, t)
    end
end

"""
    ddim_sample(schedule, denoise, initial_noise;
                timesteps=length(schedule.betas):-1:1,
                prediction_type=:epsilon, clip_sample=false)

Deterministic DDIM sampling (eta zero). `timesteps` is a strictly decreasing
vector of one-based indices, possibly omitting intermediate steps. The
initial tensor represents the first selected time. The clean endpoint
is implicit. The callback contract matches [`ddpm_sample`](@ref).
"""
function ddim_sample(schedule::DiffusionSchedule, denoise, initial_noise;
                     timesteps=length(schedule.betas):-1:1,
                     prediction_type=:epsilon, clip_sample::Bool=false)
    x = _ddpm_preflight(schedule, initial_noise, prediction_type)
    steps = _ddim_timesteps(schedule, timesteps)
    return _ddim_reverse(schedule, denoise, x, steps, prediction_type, clip_sample)
end

function _ddim_timesteps(schedule, timesteps)
    timesteps isa AbstractVector && 1 <= length(timesteps) <= length(schedule.betas) ||
        throw(ArgumentError("expected a nonempty, strictly decreasing timestep vector"))
    steps = map(t -> _ddpm_time(schedule, t), cpu_device()(timesteps))
    all(i -> steps[i] < steps[i-1], 2:length(steps)) ||
        throw(ArgumentError("DDIM timesteps must be strictly decreasing"))
    return steps
end

function _ddim_reverse(schedule, denoise, x, steps, prediction_type, clip_sample)
    for (i, t) in enumerate(steps)
        prediction = denoise(x, t)
        clean = _ddpm_clean(schedule, x, prediction, t, prediction_type, clip_sample)
        i == length(steps) && return _ddpm_like(x, clean)
        # Clipping changes the decomposition of x, so recompute epsilon.
        epsilon = if clip_sample || prediction_type === :sample
            diffusion_epsilon_from_sample(schedule, x, clean, t)
        elseif prediction_type === :velocity
            diffusion_epsilon_from_velocity(schedule, x, prediction, t)
        else
            prediction
        end
        x = _ddpm_like(x, diffusion_ddim_step(schedule, clean, epsilon, t;
                                              previous_timestep=steps[i+1]))
    end
end
