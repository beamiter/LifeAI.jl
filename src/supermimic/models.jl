# Architecture adapted from HybridRobotics/supermimic models.py (Apache-2.0).
function mimic_mlp(input, widths, output)
    layers = ()
    for width in widths
        layers = (layers..., Lux.Dense(input => width), Lux.LayerNorm((width,), NNlib.gelu; dims=1))
        input = width
    end
    return Lux.Chain(layers..., Lux.Dense(input => output))
end

mutable struct RunningMoments
    count::Int
    average::Matrix{Float32}
    variance::Matrix{Float32}
end

RunningMoments(features::Int) =
    RunningMoments(0, zeros(Float32, features, 1), ones(Float32, features, 1))

function update_moments!(moments::RunningMoments, batch)
    n = size(batch, 2)
    avg = mean(batch; dims=2)
    var = mean(abs2, batch .- avg; dims=2)
    fraction = Float32(n / (moments.count + n))
    difference = avg .- moments.average
    moments.variance .= (1f0 - fraction) .* moments.variance .+
        fraction .* (var .+ (1f0 - fraction) .* abs2.(difference))
    moments.average .+= fraction .* difference
    moments.count += n
    return moments
end

normalize_features(moments, x) =
    (x .- moments.average) ./ (sqrt.(max.(moments.variance, 0f0)) .+ 1f-2)

# Empirical moments are updated during collection, outside differentiation.
Zygote.@adjoint function normalize_features(moments::RunningMoments, x)
    divisor = sqrt.(max.(moments.variance, 0f0)) .+ 1f-2
    pullback(gradient) = (nothing, gradient ./ divisor)
    return (x .- moments.average) ./ divisor, pullback
end

struct Learner{M,P,S,O}
    model::M
    parameters::P
    state::S
    optimizer::O
end

function Learner(rng, model, rule)
    parameters, state = Lux.setup(rng, model)
    return Learner(model, parameters, state, Optimisers.setup(rule, parameters))
end

predict(model, x, parameters, state) = first(Lux.apply(model, x, parameters, state))
predict(learner::Learner, x) = predict(learner.model, x, learner.parameters, learner.state)

# Keep the serialized Lux layers and their forward implementation, while using
# the closed-form LayerNorm pullback for the MLPs built above.
function predict(model::Lux.Chain, x::AbstractMatrix, parameters, state)
    return _mimic_chain(_mimic_layer, values(model.layers), x, values(parameters), values(state))
end

_mimic_chain(forward, ::Tuple{}, x, ::Tuple{}, ::Tuple{}) = x
function _mimic_chain(forward, layers::Tuple, x, parameters::Tuple, states::Tuple)
    y = forward(first(layers), x, first(parameters), first(states))
    return _mimic_chain(forward, Base.tail(layers), y, Base.tail(parameters), Base.tail(states))
end

_mimic_layer(layer, x, parameters, state) = first(Lux.apply(layer, x, parameters, state))
function _mimic_layer(layer::Lux.LayerNorm, x, parameters, state, input_only=Val(false))
    if _mimic_analytic_normalization(layer, x, parameters)
        return _mimic_layernorm(layer, x, parameters, state, input_only)
    end
    return first(Lux.apply(layer, x, parameters, state))
end

_mimic_analytic_normalization(layer, x, parameters) =
    layer.activation === NNlib.gelu && layer.dims == 1 &&
    hasproperty(parameters, :scale) && hasproperty(parameters, :bias) &&
    eltype(x) === eltype(parameters.scale) === eltype(parameters.bias)

_mimic_layernorm(layer, x, parameters, state, input_only) = first(Lux.apply(layer, x, parameters, state))

Zygote.@adjoint function _mimic_layernorm(layer, x, parameters, state, ::Val{input_only}) where {input_only}
    y = first(Lux.apply(layer, x, parameters, state))
    centered = x .- mean(x; dims=1)
    reciprocal = inv.(sqrt.(mean(abs2, centered; dims=1) .+ layer.epsilon))
    normalized = centered .* reciprocal
    affine = normalized .* parameters.scale .+ parameters.bias
    function normalization_pullback(dy)
        activation_gradient = dy .* NNlib.deriv_gelu_tanh.(affine)
        scaled = activation_gradient .* parameters.scale
        dx = reciprocal .* (scaled .- mean(scaled; dims=1) .-
            normalized .* mean(scaled .* normalized; dims=1))
        dparameters = input_only ? nothing : (bias=sum(activation_gradient; dims=2),
            scale=sum(activation_gradient .* normalized; dims=2))
        return nothing, dx, dparameters, nothing, nothing
    end
    return y, normalization_pullback
end

# Frozen dynamics and value networks in actor rollouts only need their input
# gradients. Their stored parameters still participate in the forward pass.
predict_frozen(model, x, parameters, state) = predict(model, x, parameters, state)
function predict_frozen(model::Lux.Chain, x::AbstractMatrix, parameters, state)
    return _mimic_chain(_mimic_input_layer, values(model.layers), x, values(parameters), values(state))
end

_mimic_input_layer(layer, x, parameters, state) = _mimic_layer(layer, x, parameters, state)
_mimic_input_layer(layer::Lux.LayerNorm, x, parameters, state) =
    _mimic_layer(layer, x, parameters, state, Val(true))
function _mimic_input_layer(layer::Lux.Dense, x, parameters, state)
    if layer.activation === identity && eltype(x) === eltype(parameters.weight)
        return _mimic_dense_input(layer, x, parameters, state)
    end
    return _mimic_layer(layer, x, parameters, state)
end

_mimic_dense_input(layer, x, parameters, state) = first(Lux.apply(layer, x, parameters, state))
Zygote.@adjoint function _mimic_dense_input(layer, x, parameters, state)
    y = first(Lux.apply(layer, x, parameters, state))
    return y, dy -> (nothing, parameters.weight' * dy, nothing, nothing)
end

# Clip the norm across all leaves together, then clip actor gradient elements.
gradient_energy(x::AbstractArray) = sum(abs2, x)
gradient_energy(x::NamedTuple) = sum(gradient_energy, values(x); init=0f0)
gradient_energy(x::Tuple) = sum(gradient_energy, x; init=0f0)
gradient_energy(::Nothing) = 0f0
scale_gradient!(x::AbstractArray, scale) = (x .*= scale)
scale_gradient!(x::NamedTuple, scale) = foreach(g -> scale_gradient!(g, scale), values(x))
scale_gradient!(x::Tuple, scale) = foreach(g -> scale_gradient!(g, scale), x)
scale_gradient!(::Nothing, scale) = nothing

function apply_update!(learner::Learner, loss, gradient)
    norm = sqrt(gradient_energy(gradient))
    isfinite(loss) && isfinite(norm) ||
        throw(DomainError((loss, norm), "nonfinite SuperMimic loss or gradient"))
    if norm > 1f0
        scale_gradient!(gradient, inv(norm))
    end
    Optimisers.update!(learner.optimizer, learner.parameters, gradient)
    return norm
end

struct MotionPolicy{E,D,P,S}
    encoder::E
    decoder::D
    parameters::P
    state::S
    sensor_moments::RunningMoments
    goal_moments::RunningMoments
    goal_frames::Int
    goal_stride::Int
    action_clip::Float32
    representation::Symbol
end

function predict_action(policy::MotionPolicy, sensor, goal, parameters=policy.parameters)
    goal = normalize_features(policy.goal_moments, goal)
    sensor = normalize_features(policy.sensor_moments, sensor)
    latent = tanh.(predict(policy.encoder, goal, parameters.encoder, policy.state.encoder))
    action = predict(policy.decoder, vcat(latent, sensor), parameters.decoder, policy.state.decoder)
    return clamp.(action, -policy.action_clip, policy.action_clip)
end

"""Return raw policy actions for batched generalized states and reference windows."""
function policy_action(policy::MotionPolicy, task::GenCoordTask, state, references)
    dynamics_task = representation_task(policy.representation, task)
    x = model_state(dynamics_task, state)
    return predict_action(policy, state_features(dynamics_task, x), actor_goal(dynamics_task, x, references))
end
