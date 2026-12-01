import LifeAI
import Lux, Enzyme, Reactant, Zygote
using Random, Statistics, LinearAlgebra
const SM = LifeAI.SuperMimic

function reactant_wm_loss(task, model, parameters, modelstate, states, actions, scale, offset)
    x = states[:, :, 1]
    loss = zero(eltype(states))
    for step in axes(actions, 3)
        features = SM.state_features(task, x) ./ 1.01f0
        targets = (actions[:, :, step] .* scale .+ offset) ./ 1.01f0
        delta = first(Lux.apply(model, vcat(features, targets), parameters, modelstate))
        x = SM.integrate_state(task, x, delta)
        loss += SM.dynamics_error(task, x, states[:, :, step + 1])
    end
    return loss / size(actions, 3)
end

function reactant_wm_gradient(task, model, parameters, modelstate, states, actions, scale, offset)
    gradient = Enzyme.make_zero(parameters)
    _, loss = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.ReverseWithPrimal),
        reactant_wm_loss, Enzyme.Active, Enzyme.Const(task), Enzyme.Const(model),
        Enzyme.Duplicated(parameters, gradient), Enzyme.Const(modelstate),
        Enzyme.Const(states), Enzyme.Const(actions), Enzyme.Const(scale), Enzyme.Const(offset))
    return loss, gradient
end

"""Pure unrolled MaxCoord objective for Reactant/Enzyme tracing.

The seven losses use the same channel weights and final mean as the host
rollout. Model and simulator settings are compile-time values; parameters and
motion/action arrays remain runtime arguments.
"""
function reactant_wm_loss(task::SM.MaxCoordTask, model, parameters, model_state,
                              states, actions, scale, offset)
    x = states[:, :, 1]
    features = SM.state_features(task, x)
    steps = size(actions, 3)
    loss = zero(eltype(states))
    for t in 1:steps
        command = (actions[:, :, t] .* scale .+ offset) ./ 1.01f0
        input = vcat(features ./ 1.01f0, command)
        delta = first(Lux.apply(model, input, parameters, model_state))
        x = SM.integrate_state(task, x, delta)
        features = SM.state_features(task, x)
        target = states[:, :, t + 1]
        target_features = SM.state_features(task, target)
        loss += SM._maxcoord_feature_error(task, x, target, features, target_features)
    end
    return loss / steps
end
