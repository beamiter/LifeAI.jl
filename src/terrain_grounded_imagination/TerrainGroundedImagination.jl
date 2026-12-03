module TerrainGroundedImagination

using Random
using Statistics: mean
import Lux, NNlib, Zygote
import ..SuperMimic
import ..WatchYourStep

include("terrain.jl")
include("dynamics.jl")
include("kinematics.jl")
include("imagination.jl")
include("policy.jl")
include("reward.jl")

export HeightMap, TerrainFeatures, terrain_height, terrain_height_nearest, terrain_support, terrain_lava, terrain_edge
export world_model_terrain, critic_terrain_scan, hole_margin, foot_contact_geometry, sole_terrain_context
export ImpulseWorldModel, setup_impulse_world_model, invariant_robot_features, apply_contact_impulse, impulse_step
export grounded_state_error, normalize_dynamics_conditioning
export GroundedKinematics, contact_kinematics, grounded_context, grounded_step
export grounded_policy_observation, grounded_critic_features
export ISAAC_G1_JOINT_ORDER, g1_joint_permutation, load_g1_kinematics
export imagine_rollout, event_cut_lambda_returns, critic_lambda_targets, supervised_rollout_loss
export Policy, Critic, update_norms, advance_history
export GroundedRewardConfig, GroundedReward, grounded_reward, grounded_soft_termination

end
