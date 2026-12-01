module SuperMimicTests

using Test
using Random
using Serialization
import LifeAI
using LifeAI.SuperMimic
import LifeAI.SuperMimic: state, reset!, step!, record!, sample_starts,
    sample_sequences, _sequence_available, state_dim, delta_dim, integrate_state,
    dynamics_error, state_features, policy_goal, DifferentiableSkeleton,
    body_kinematics, tracking_reward, _sm_parts, MaxCoordTask, generalized_state,
    model_state, UnstableSimulation, dynamics_rollout_loss

include("test_geometry.jl")
include("test_maxcoord.jl")
include("test_mlp.jl")
include("test_replay.jl")
include("test_training.jl")

end
