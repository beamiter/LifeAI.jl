using Test

@testset "Watch Your Step predictor and deterministic actor" begin
    first_weight = Float32[1 0; 0 1]
    last_weight = Float32[1 0; 0 1]
    predictor = FootholdPredictor((first_weight, last_weight), (zeros(2), zeros(2)),
        (ones(2),), (zeros(2),), zeros(2), ones(2))
    expected = inv(sqrt(1f0 + 1f-5))
    @test predict_footholds(predictor, Float32[1, -1]) ≈ Float32[expected, -0.1f0 * expected]
    @test predict_footholds(predictor, Float32[1 -1; -1 1]) ≈
        Float32[expected -0.1f0*expected; -0.1f0*expected expected]
    @test_throws DimensionMismatch predict_footholds(predictor, ones(3))
    @test_throws ArgumentError predict_footholds(predictor, [NaN, 0])
    @test_throws ArgumentError FootholdPredictor((first_weight,), (zeros(2),), (), (), zeros(2), zeros(2))
    actor = FootholdActor((first_weight, last_weight), (zeros(2), Float32[1, 2]))
    @test policy_action(actor, Float32[-1, 3]) ≈ Float32[exp(-1f0), 5]
end

@testset "Watch Your Step G1 evaluation observation and action" begin
    state = Float32.(1:70)
    last_action = fill(20f0, 29)
    scan = fill(-2f0, 102)
    observed = policy_observation(state, last_action, scan)
    @test length(observed) == 201
    @test observed[1:3] == Float32[1, 2, 3]
    @test observed[4:6] == state[4:6] .* 0.2f0
    @test observed[7:41] == state[7:41]
    @test observed[42:70] == state[42:70] .* 0.05f0
    @test observed[71:99] == fill(10f0, 29)
    @test observed[100:201] == fill(-1f0, 102)
    @test state == Float32.(1:70)
    @test g1_joint_targets([2, -2], [1, 0]) == Float32[1.5, -0.5]

    feet = Float32[0, 0.1, 0, -0.1]
    predictor = FootholdPredictor((zeros(Float32, 4, 70),), (feet,), (), (), zeros(70), ones(70))
    actor = FootholdActor((zeros(Float32, 29, 201),), (Float32.(1:29),))
    result = watch_your_step_action(predictor, actor, state, last_action, fill(0.25f0, 33 * 21);
        root_pos_w=(0f0, 0f0, 0.8f0), root_quat_w=(1f0, 0f0, 0f0, 0f0),
        sensor_pos_w=(0f0, 0f0, 1f0), sensor_quat_w=(1f0, 0f0, 0f0, 0f0))
    @test result.footholds == feet
    @test result.scan[3:51] == result.scan[54:102] == fill(0.25f0, 49)
    @test result.action == Float32.(1:29)
end
