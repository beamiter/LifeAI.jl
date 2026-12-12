using Test
using LifeAI.TerrainGroundedImagination

@testset "Terrain-Grounded Imagination" begin
    include("test_terrain.jl")
    include("test_dynamics.jl")
    include("test_kinematics.jl")
    include("test_imagination.jl")
    include("test_policy.jl")
    include("test_reward.jl")
    include("test_rollout_metrics.jl")
    include("test_action_readout.jl")
end
