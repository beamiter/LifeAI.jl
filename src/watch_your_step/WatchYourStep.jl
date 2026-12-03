module WatchYourStep

using Random, Statistics, LinearAlgebra
import Lux, NNlib, Optimisers, Zygote
import ..LifeAI: open_safetensors_reader, read_safetensors_tensor

include("perception.jl")
include("models.jl")
include("training.jl")

export FootholdPredictor, FootholdActor, predict_footholds, policy_action
export load_foothold_predictor, load_watch_your_step
export foothold_state, foothold_scan, policy_observation, watch_your_step_action, g1_joint_targets
export detect_foothold_resets, foothold_labels, foothold_training_samples, fit_foothold_predictor,
    should_refit_footholds

end
