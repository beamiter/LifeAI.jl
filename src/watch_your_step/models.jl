# Architecture and observation conventions adapted from ETH Zürich's MIT-licensed
# foothold-prediction-model, revision 284555bddc9ef4817d82be0a3f6491fbe7a32af4.

function _fpm_affine_layers(weights, biases)
    !isempty(weights) && length(weights) == length(biases) ||
        throw(ArgumentError("Watch Your Step requires matching, nonempty weight and bias lists"))
    matrices = Matrix{Float32}[Matrix{Float32}(weight) for weight in weights]
    offsets = Vector{Float32}[collect(Float32, vec(bias)) for bias in biases]
    for i in eachindex(matrices)
        size(matrices[i], 1) == length(offsets[i]) && min(size(matrices[i])...) > 0 ||
            throw(DimensionMismatch("invalid Watch Your Step affine layer $i"))
        i == 1 || size(matrices[i], 2) == size(matrices[i-1], 1) ||
            throw(DimensionMismatch("incompatible Watch Your Step affine layers at $i"))
        all(isfinite, matrices[i]) && all(isfinite, offsets[i]) ||
            throw(ArgumentError("Watch Your Step affine parameters must be finite"))
    end
    return matrices, offsets
end

"""Immutable network description for the normalized foothold predictor in Watch Your Step."""
struct FootholdPredictor
    weights::Vector{Matrix{Float32}}
    biases::Vector{Vector{Float32}}
    norm_scales::Vector{Vector{Float32}}
    norm_biases::Vector{Vector{Float32}}
    input_mean::Vector{Float32}
    input_std::Vector{Float32}
    epsilon::Float32
    negative_slope::Float32

    function FootholdPredictor(weights, biases, norm_scales, norm_biases, input_mean, input_std;
            epsilon=1f-5, negative_slope=0.1f0)
        weights, biases = _fpm_affine_layers(weights, biases)
        count = length(weights) - 1
        length(norm_scales) == length(norm_biases) == count ||
            throw(DimensionMismatch("each hidden foothold layer requires LayerNorm parameters"))
        scales = Vector{Float32}[collect(Float32, vec(scale)) for scale in norm_scales]
        offsets = Vector{Float32}[collect(Float32, vec(offset)) for offset in norm_biases]
        for i in 1:count
            length(scales[i]) == length(offsets[i]) == size(weights[i], 1) ||
                throw(DimensionMismatch("invalid foothold LayerNorm width at layer $i"))
            all(isfinite, scales[i]) && all(isfinite, offsets[i]) ||
                throw(ArgumentError("foothold LayerNorm parameters must be finite"))
        end
        mean = collect(Float32, vec(input_mean))
        std = collect(Float32, vec(input_std))
        length(mean) == length(std) == size(first(weights), 2) ||
            throw(DimensionMismatch("foothold normalization must match the predictor input"))
        all(isfinite, mean) && all(x -> isfinite(x) && x > 0f0, std) ||
            throw(ArgumentError("foothold normalization requires finite means and positive standard deviations"))
        iseven(size(last(weights), 1)) || throw(DimensionMismatch("footholds require paired XY coordinates"))
        epsilon, slope = Float32(epsilon), Float32(negative_slope)
        isfinite(epsilon) && epsilon > 0f0 && isfinite(slope) && 0f0 <= slope <= 1f0 ||
            throw(ArgumentError("invalid foothold LayerNorm epsilon or LeakyReLU slope"))
        return new(weights, biases, scales, offsets, mean, std, epsilon, slope)
    end
end

function _fpm_input(x::AbstractVecOrMat, width)
    size(x, 1) == width || throw(DimensionMismatch("expected $width Watch Your Step input features"))
    result = Float32.(x)
    all(isfinite, result) || throw(ArgumentError("Watch Your Step observations must be finite Float32 values"))
    return result
end

"""Predict planar footholds from a feature vector or a feature-by-sample matrix."""
function predict_footholds(model::FootholdPredictor, state::AbstractVecOrMat)
    x = (_fpm_input(state, length(model.input_mean)) .- model.input_mean) ./ model.input_std
    for i in eachindex(model.norm_scales)
        x = model.weights[i] * x .+ model.biases[i]
        centered = x .- mean(x; dims=1)
        normalized = centered ./ sqrt.(mean(abs2, centered; dims=1) .+ model.epsilon)
        affine = normalized .* model.norm_scales[i] .+ model.norm_biases[i]
        x = max.(affine, affine .* model.negative_slope)
    end
    return last(model.weights) * x .+ last(model.biases)
end

"""The deterministic ELU actor from the released G1 demonstration."""
struct FootholdActor
    weights::Vector{Matrix{Float32}}
    biases::Vector{Vector{Float32}}

    function FootholdActor(weights, biases)
        return new(_fpm_affine_layers(weights, biases)...)
    end
end

_fpm_elu(x) = x >= 0f0 ? x : expm1(x)

function policy_action(model::FootholdActor, observation::AbstractVecOrMat)
    x = _fpm_input(observation, size(first(model.weights), 2))
    for i in 1:(length(model.weights)-1)
        x = _fpm_elu.(model.weights[i] * x .+ model.biases[i])
    end
    return last(model.weights) * x .+ last(model.biases)
end

"""Assemble evaluation-mode G1 actor observations in Isaac Lab's term order."""
function policy_observation(system_state::AbstractVector, last_action::AbstractVector, scan::AbstractVector)
    joints = length(last_action)
    joints > 0 || throw(ArgumentError("the last-action vector must include the controlled joints"))
    state = _fpm_input(system_state, 12 + 2joints)
    actions = _fpm_input(last_action, joints)
    terrain = _fpm_input(scan, length(scan))
    state[4:6] .*= 0.2f0
    state[(13+joints):end] .*= 0.05f0
    return vcat(state, clamp.(actions, -10f0, 10f0), clamp.(terrain, -1f0, 1f0))
end

"""Run one Watch Your Step inference step from simulator state and terrain ray hits."""
function watch_your_step_action(predictor::FootholdPredictor, actor::FootholdActor,
        system_state::AbstractVector, last_action::AbstractVector, ray_hit_z_w; scan_kwargs...)
    footholds = predict_footholds(predictor, system_state)
    scan = foothold_scan(footholds, ray_hit_z_w; scan_kwargs...)
    observation = policy_observation(system_state, last_action, scan)
    action = policy_action(actor, observation)
    length(action) == length(last_action) || throw(DimensionMismatch("actor action width does not match the joints"))
    return (; footholds, scan, observation, action)
end

"""Convert G1 actor actions to joint position targets in the same joint order."""
function g1_joint_targets(action::AbstractVector, default_position::AbstractVector; scale=0.25f0)
    scale = Float32(scale)
    isfinite(scale) && scale > 0f0 || throw(ArgumentError("joint action scale must be finite and positive"))
    rest = _fpm_input(default_position, length(action))
    return rest .+ scale .* _fpm_input(action, length(rest))
end

function _fpm_checkpoint_layers(reader, prefix)
    n = count(name -> startswith(name, prefix * ".") && endswith(name, ".weight"), keys(reader))
    n > 0 || throw(ArgumentError("missing Watch Your Step layers with prefix `$prefix`"))
    indices = 0:(n-1)
    all(i -> haskey(reader, "$prefix.$i.weight") && haskey(reader, "$prefix.$i.bias"), indices) ||
        throw(ArgumentError("Watch Your Step layers for `$prefix` must be contiguous weight/bias pairs"))
    weights = [read_safetensors_tensor(reader, "$prefix.$i.weight") for i in indices]
    biases = [read_safetensors_tensor(reader, "$prefix.$i.bias") for i in indices]
    return weights, biases
end

function _load_foothold_predictor(reader)
    weights, biases = _fpm_checkpoint_layers(reader, "predictor.dense")
    hidden = 0:(length(weights)-2)
    scales = [read_safetensors_tensor(reader, "predictor.norm.$i.weight") for i in hidden]
    offsets = [read_safetensors_tensor(reader, "predictor.norm.$i.bias") for i in hidden]
    mean = read_safetensors_tensor(reader, "predictor.input_mean")
    std = read_safetensors_tensor(reader, "predictor.input_std")
    return FootholdPredictor(weights, biases, scales, offsets, mean, std)
end

"""Load the foothold predictor from a converted Watch Your Step safetensors checkpoint."""
load_foothold_predictor(path::AbstractString) = _load_foothold_predictor(open_safetensors_reader(path))

"""Load the checkpoint's foothold predictor and deterministic G1 actor."""
function load_watch_your_step(path::AbstractString)
    reader = open_safetensors_reader(path)
    predictor = _load_foothold_predictor(reader)
    actor = FootholdActor(_fpm_checkpoint_layers(reader, "actor.dense")...)
    return (; predictor, actor)
end
