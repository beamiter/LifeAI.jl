using Lux: testmode

function _diffusion_forward(model, input, ps, st)
    prediction, next = model(input, ps, st)
    _ddpm_tensor(prediction)
    _diffusion_matching_axes(first(input), prediction)
    return prediction, next
end

"""
    ddpm_loss(model, batch, ps, st; labels=nothing, weights=nothing, reduction=:mean)

Run a Lux denoiser on a batch from [`ddpm_training_batch`](@ref). Return
`(loss, updated_state)`. Draw the batch before differentiation to keep the
noise, target and timesteps fixed during the gradient calculation.
For a class-conditioned [`DiT`](@ref), use label 0 for dropped conditions.
"""
function ddpm_loss(model, batch, ps, st; labels=nothing, weights=nothing, reduction=:mean)
    input = isnothing(labels) ? (batch.noisy, batch.timesteps) :
                               (batch.noisy, batch.timesteps, labels)
    prediction, next = _diffusion_forward(model, input, ps, st)
    target = batch.target
    if eltype(prediction) !== eltype(target)
        # Lux can promote a low-precision input to the parameter precision.
        _ddpm_tensor(target)
        T = promote_type(eltype(prediction), eltype(target))
        return ddpm_loss(T.(prediction), T.(target); weights, reduction), next
    end
    return ddpm_loss(prediction, target; weights, reduction), next
end

"""
    diffusion_denoiser(model, ps, st; labels=nothing, guidance_scale=1)

Adapt a Lux denoiser to the `(x, t) -> prediction` callback used by
[`ddpm_sample`](@ref) and [`ddim_sample`](@ref). Each call starts with the
same test-mode state and returns a prediction in the input precision.
For classifier-free guidance, pass labels and a finite
nonnegative scale. Scale 0 selects the null condition, 1 uses only the
specified labels, and other scales return `null + scale * (conditioned - null)`.
The model must have learned both labeled and null predictions during training.
"""
function diffusion_denoiser(model, ps, st; labels=nothing, guidance_scale=1)
    guidance_scale isa Real && !(guidance_scale isa Bool) && 0 <= guidance_scale < Inf ||
        throw(ArgumentError("guidance_scale must be finite and nonnegative"))
    isnothing(labels) && !isone(guidance_scale) &&
        throw(ArgumentError("classifier-free guidance requires labels"))
    state = testmode(st)
    function denoise(x, t)
        if isnothing(labels) || iszero(guidance_scale)
            return _ddpm_like(x, first(_diffusion_forward(model, (x, t), ps, state)))
        end
        scale = eltype(x)(guidance_scale)
        isfinite(scale) || throw(ArgumentError("guidance_scale overflows the input type"))
        conditioned, _ = _diffusion_forward(model, (x, t, labels), ps, state)
        isone(guidance_scale) && return _ddpm_like(x, conditioned)
        unconditioned, _ = _diffusion_forward(model, (x, t), ps, state)
        return _ddpm_like(x, unconditioned .+ scale .* (conditioned .- unconditioned))
    end
    return denoise
end
