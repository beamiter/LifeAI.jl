using Test

module Chapter163Motion
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "qwen3_vl_motion.jl"))
end

@testset "Chapter 163 threshold-confirmed motion turns" begin
    motion = Chapter163Motion.motion_turns
    indices = collect(0:255)
    # Normalize each synthetic axis by its known range.
    x = [10.0 * abs(mod(t, 200) - 100) for t in indices]
    y = [1000.0 / 68 * abs(mod(2t, 136) - 68) for t in indices]
    @test motion(indices, x) == (; initial=-1, turns=[100, 200])
    @test motion(indices, y) == (; initial=-1, turns=collect(34:34:238))
    sampled = collect(0:8:248)
    @test motion(sampled, x[sampled .+ 1]) == (; initial=-1, turns=[96, 200])
    @test motion(sampled, y[sampled .+ 1]) == (; initial=-1, turns=[32, 64, 104, 136, 168, 200, 240])
    @test motion([0, 9, 30], [500.0, 500.0, 500.0]) == (; initial=0, turns=Int[])
    @test motion([0, 1, 2, 3, 4], [500, 550, 470, 590, 510]) == (; initial=0, turns=Int[])
    @test motion([0, 1], [0, 120]) == (; initial=1, turns=Int[])
    @test motion([0, 1], [120, 0]) == (; initial=-1, turns=Int[])
    # The plateau uses its first extremum frame, independent of time gaps.
    @test motion([0, 3, 10, 11, 30, 90, 100], [100, 220, 400, 400, 280, 100, 220]) ==
        (; initial=1, turns=[10, 90])
    @test motion([0, 3, 10, 11, 30, 90, 100], [900, 780, 600, 600, 720, 900, 780]) ==
        (; initial=-1, turns=[10, 90])
    # Unconfirmed reversal and excursions before the first threshold stay silent.
    @test motion([0, 1, 2, 3, 4], [100, 30, 220, 400, 281]) == (; initial=1, turns=Int[])
    @test motion([0, 1, 2, 3, 4], [100, 30, 220, 400, 280]) == (; initial=1, turns=[3])
    @test motion([10, 20, 99], [0, 1000, 0]; threshold=1000) == (; initial=1, turns=[20])
    for (ids, values) in (
        (Int[], Float64[]), ([0], [1]), ([0, 1], [1]),
        ([-1, 0], [0, 1]), ([0, 0], [0, 1]), ([1, 0], [0, 1]),
        ([0.0, 1.0], [0, 1]), ([false, true], [0, 1]),
        ([0, 1], [-1, 0]), ([0, 1], [0, 1001]),
        ([0, 1], [0, NaN]), ([0, 1], [Inf, 0]), ([0, 1], [0, -Inf]),
    )
        @test_throws ArgumentError motion(ids, values)
    end
    for threshold in (0, -1, NaN, Inf, true)
        @test_throws ArgumentError motion([0, 1], [0, 100]; threshold)
    end
end
