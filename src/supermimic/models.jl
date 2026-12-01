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
    goal = policy_goal(dynamics_task, x, references)
    return predict_action(policy, state_features(dynamics_task, x), goal.actor)
end
