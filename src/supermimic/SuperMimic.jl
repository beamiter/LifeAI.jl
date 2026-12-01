module SuperMimic

using Random
using Statistics
using Serialization
using Libdl
import Lux
import NNlib
import Optimisers
import Zygote

include("gencoord.jl")
include("maxcoord.jl")
include("replay.jl")
include("models.jl")
include("training.jl")
include("mujoco.jl")

export GenCoordTask, MaxCoordTask, representation_task, TrainingConfig, Trainer, MotionLibrary, Collector,
    ReplayBuffer, MuJoCoEnv, G1_TRACKED_BODIES, load_motion, load_skeleton, state, reset!, step!, policy_action,
    collect!, train_iteration!, evaluate_policy!, save_policy, load_policy

end
