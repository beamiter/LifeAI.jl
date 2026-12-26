using Lux: testmode

function _diffusion_input(x, t, labels, condition)
    if !isnothing(condition)
        isnothing(labels) || throw(ArgumentError("choose either labels or a condition"))
        return (x, t, condition)
    end
    return isnothing(labels) ? (x, t) : (x, t, labels)
end

function _diffusion_forward(model, input, ps, st)
    prediction, next = model(input, ps, st)
    _ddpm_tensor(prediction)
    _diffusion_matching_axes(first(input), prediction)
    return prediction, next
end

"""
    ddpm_loss(model, batch, ps, st; labels=nothing, condition=nothing,
              weights=nothing, reduction=:mean)

Run a Lux denoiser on a batch from [`ddpm_training_batch`](@ref). Return
`(loss, updated_state)`. Draw the batch before differentiation to keep the
noise, target and timesteps fixed during the gradient calculation.
For [`DiT`](@ref), use label 0 for dropped conditions. For [`TextDiT`](@ref),
pass a `condition` from [`clip_text_condition`](@ref), encoding an empty
string in place of each dropped prompt.
"""
function ddpm_loss(model, batch, ps, st; labels=nothing, condition=nothing,
                   weights=nothing, reduction=:mean)
    input = _diffusion_input(batch.noisy, batch.timesteps, labels, condition)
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

function _check_guidance_scale(scale)
    scale isa Real && !(scale isa Bool) && 0 <= scale < Inf ||
        throw(ArgumentError("guidance_scale must be finite and nonnegative"))
end

"""
    diffusion_denoiser(model, ps, st; labels=nothing, condition=nothing,
                       negative_condition=nothing, guidance_scale=1)

Adapt a Lux denoiser to the `(x, t) -> prediction` callback used by
[`ddpm_sample`](@ref) and [`ddim_sample`](@ref). Each call starts with the
same test-mode state and returns a prediction in the input precision.

Pass class `labels` or a text `condition`. For guided text sampling also
pass a `negative_condition`, usually the encoding of empty prompts. Class
guidance uses the learned null label. Scale 0 selects only the baseline,
1 uses only the positive prediction, and other finite nonnegative scales
return `baseline + scale * (positive - baseline)`.
"""
function diffusion_denoiser(model, ps, st; labels=nothing, condition=nothing,
                            negative_condition=nothing, guidance_scale=1)
    _check_guidance_scale(guidance_scale)
    if isnothing(condition)
        isnothing(negative_condition) || throw(ArgumentError("negative_condition needs a condition"))
        isnothing(labels) && !isone(guidance_scale) &&
            throw(ArgumentError("classifier-free guidance requires labels or a condition"))
    else
        isnothing(labels) || throw(ArgumentError("choose either labels or a condition"))
        !isone(guidance_scale) && isnothing(negative_condition) &&
            throw(ArgumentError("guided text sampling requires a negative_condition"))
    end
    state = testmode(st)
    function denoise(x, t)
        scale = eltype(x)(guidance_scale)
        isfinite(scale) || throw(ArgumentError("guidance_scale overflows the input type"))
        base_input = _diffusion_input(x, t, nothing, negative_condition)
        if iszero(guidance_scale)
            return _ddpm_like(x, first(_diffusion_forward(model, base_input, ps, state)))
        end
        input = _diffusion_input(x, t, labels, condition)
        conditioned, _ = _diffusion_forward(model, input, ps, state)
        isone(guidance_scale) && return _ddpm_like(x, conditioned)
        baseline, _ = _diffusion_forward(model, base_input, ps, state)
        # Difference of two representable Float16 predictions can overflow.
        T = promote_type(Float32, eltype(x), eltype(conditioned), eltype(baseline))
        guided = T.(baseline) .+ T(guidance_scale) .* (T.(conditioned) .- T.(baseline))
        return _ddpm_like(x, guided)
    end
    return denoise
end
