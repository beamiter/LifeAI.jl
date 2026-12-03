using Test, Random
using LifeAI.WatchYourStep: detect_foothold_resets, foothold_labels, foothold_training_samples,
    fit_foothold_predictor, predict_footholds, should_refit_footholds

@testset "Watch Your Step future contact supervision" begin
    contacts = falses(2, 8, 2)
    contacts[1, :, 1] .= [0, 1, 1, 0, 0, 1, 1, 0]
    contacts[2, :, 1] .= [1, 1, 0, 1, 0, 1, 1, 1]
    contacts[:, :, 2] .= contacts[:, :, 1]
    root = zeros(Float32, 7, 8, 2)
    root[4, :, :] .= 1
    feet = zeros(Float32, 3, 2, 8, 2)
    feet[1, 1, :, :] .= 1:8
    feet[2, 1, :, :] .= 0.1f0
    feet[1, 2, :, :] .= 1:8
    feet[2, 2, :, :] .= -0.1f0

    labels = foothold_labels(contacts, root, feet)
    @test size(labels) == (4, 8, 2)
    @test labels[1, :, 1] == Float32[2, 6, 6, 6, 6, 8, 8, 8]
    @test labels[3, :, 1] == Float32[4, 4, 4, 6, 6, 8, 8, 8]
    @test labels[2, :, 1] == fill(0.1f0, 8)
    @test labels[4, :, 1] == fill(-0.1f0, 8)
    @test labels[:, :, 1] == labels[:, :, 2]

    # A full base orientation, not just planar translation, defines XY labels.
    root[4, 1, 2] = sqrt(0.5f0)
    root[7, 1, 2] = sqrt(0.5f0)
    @test foothold_labels(contacts, root, feet)[1:2, 1, 2] ≈ Float32[0.1, -2]

    # The first environment teleports between observations 4 and 5.
    root[1, 5:8, 1] .= 100f0
    feet[1, :, 5:8, 1] .+= 100f0
    marked = detect_foothold_resets(root)
    @test findall(marked) == [CartesianIndex(4, 1)]
    labels = foothold_labels(contacts, root, feet)
    @test labels[1, :, 1] == Float32[2, 4, 4, 4, 6, 8, 8, 8]
    @test labels == foothold_labels(contacts, root, feet; resets=marked)
    @test foothold_labels(contacts, root, feet; resets=falses(8, 2))[1, 3, 1] == 106f0

    states = reshape(Float32.(1:32), 2, 8, 2)
    aligned = foothold_training_samples(states, contacts, root, feet; resets=marked)
    @test aligned.inputs == hcat(states[:, 1:7, 1], states[:, 1:7, 2])
    @test aligned.targets == hcat(labels[:, 2:8, 1], labels[:, 2:8, 2])
    @test_throws DimensionMismatch foothold_labels(contacts, root, feet; resets=falses(8, 1))
    @test_throws DimensionMismatch foothold_training_samples(states[:, 1:7, :], contacts, root, feet)
    @test_throws ArgumentError detect_foothold_resets(root; xy_jump_threshold=-1)
end

@testset "Watch Your Step supervised refit" begin
    input = randn(MersenneTwister(101), Float32, 6, 128)
    input[6, :] .= 2f0
    target = vcat(0.25f0 .* input[1:2, :], -0.25f0 .* input[3:4, :])
    fit = fit_foothold_predictor(input, target; rng=MersenneTwister(77), hidden_dims=(16, 16),
        learning_rate=0.01f0, batch_size=16, epochs=12, huber_delta=0.1f0)
    @test fit.train_samples == 102
    @test fit.validation_samples == 26
    @test isfinite(fit.validation_loss)
    @test fit.validation_loss < fit.initial_validation_loss / 2
    prediction = predict_footholds(fit.predictor, input[:, 1:3])
    @test size(prediction) == (4, 3)
    @test all(isfinite, prediction)
    @test predict_footholds(fit.predictor, input[:, 1]) ≈ prediction[:, 1]
    @test_throws ArgumentError fit_foothold_predictor(input[:, 1:2], target[:, 1:2])
    @test_throws DimensionMismatch fit_foothold_predictor(input, target[:, 1:2])

    @test !should_refit_footholds(499)
    @test should_refit_footholds(500)
    @test !should_refit_footholds(501)
    @test should_refit_footholds(1000)
    @test should_refit_footholds(3; bootstrap_iterations=1, refit_every=2)
    @test_throws ArgumentError should_refit_footholds(10; refit_every=0)
end
