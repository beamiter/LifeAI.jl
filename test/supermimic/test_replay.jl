using Test
using Random

@testset "SuperMimic replay temporal boundaries" begin
    buffer = ReplayBuffer(8, 1, 1, 1)
    rng = MersenneTwister(42)
    @test_throws ArgumentError sample_starts(rng, buffer, 1)
    for frame in 1:3
        record!(buffer, Float32[frame], Float32[frame + 1], Float32[frame],
            Float32[frame - 1], Float32[1], 1, frame, frame == 3; stream=1)
        record!(buffer, Float32[100 + frame], Float32[101 + frame], Float32[frame],
            Float32[frame - 1], Float32[2], 2, frame, frame == 3; stream=2)
    end
    batch = sample_sequences(rng, buffer, 3, 100)
    @test size(batch.states) == (1, 100, 4)
    @test size(batch.actions) == (1, 100, 3)
    @test size(batch.context) == (1, 100, 3)
    @test all(diff(batch.states; dims=3) .== 1)
    @test Set(vec(batch.states[:, :, 1])) == Set(Float32[1, 101])
    @test_throws ArgumentError sample_sequences(rng, buffer, 4, 1)
    # Populate the horizon pool before repeated overwrites to exercise updates.
    sample_sequences(rng, buffer, 2, 1)
    for frame in 1:20
        record!(buffer, Float32[200 + frame], Float32[201 + frame], Float32[frame],
            Float32[frame - 1], Float32[3], 3, frame, frame % 3 == 0; stream=3)
        sequence = sample_sequences(rng, buffer, 2, 30)
        @test all(diff(sequence.states; dims=3) .== 1)
        @test all(x -> x <= 200 || Int(x - 200) % 3 != 0, sequence.states[:, :, 1])
        for horizon in keys(buffer.sequence_pools)
            expected = Set(slot for slot in 1:length(buffer)
                if _sequence_available(buffer, slot, horizon))
            @test Set(buffer.sequence_pools[horizon]) == expected
        end
    end
    starts = sample_starts(rng, buffer, 10)
    @test size(starts.state) == (1, 10)
    @test size(starts.previous_action) == (1, 10)
    @test all(starts.clip .== 3)
    @test_throws DimensionMismatch record!(buffer, [1, 2], [2], [1], [0], [1], 1, 1, false)
    @test_throws ArgumentError record!(buffer, [NaN], [2], [1], [0], [1], 1, 1, false)
    @test length(buffer) == 8
    one = ReplayBuffer(1, 1, 1)
    record!(one, [1], [2], [1], [0], Float32[], 1, 1, false)
    sample_sequences(rng, one, 1, 1)
    record!(one, [3], [4], [1], [0], Float32[], 1, 2, true)
    @test sample_sequences(rng, one, 1, 1).states == reshape(Float32[3, 4], 1, 1, 2)
end
