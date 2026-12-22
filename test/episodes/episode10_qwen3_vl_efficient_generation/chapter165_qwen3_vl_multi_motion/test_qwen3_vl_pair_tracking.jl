using Test
module Chapter165PairTracking
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "qwen3_vl_pair_tracking.jl"))
end
@testset "Chapter 165 two-box identity association" begin
    reflect = Chapter165PairTracking.unmirror_boxes
    targets = [(0, 100, 240, 500), (700, 4, 990, 16)]
    @test reflect(targets) == [(760, 100, 1000, 500), (10, 4, 300, 16)]
    @test reflect(reflect(targets)) == targets
    associate = Chapter165PairTracking.associate_box_pairs
    box(x, y) = (x, y, x + 20, y + 20)
    a = [box(100, 100), box(160, 160), box(220, 220), box(280, 280)]
    b = [box(800, 800), box(740, 740), box(680, 680), box(620, 620)]
    result = associate([0, 5, 11, 30], [[b[1], a[1]], [a[2], b[2]], [b[3], a[3]], [b[4], a[4]]])
    @test result.tracks == (a, b)
    @test result.swapped == [true, false, true, true]
    @test length(result.margins) == 3 && all(>(10), result.margins)
    # Identities cross vertical order while remaining separated horizontally.
    lower = [box(100, 300), box(100, 450), box(100, 600)]
    upper = [box(700, 600), box(700, 450), box(700, 300)]
    crossed = associate([0, 10, 20], [[lower[1], upper[1]], [upper[2], lower[2]], [lower[3], upper[3]]])
    @test crossed.tracks == (lower, upper)
    @test crossed.swapped == [false, true, false]
    @test associate([0], [[box(300, 100), box(100, 100)]]).swapped == [true]
    @test_throws ArgumentError associate([0], [[box(100, 100), box(100, 100)]])
    @test_throws ArgumentError associate([0, 1], [[box(100, 400), box(700, 400)], [box(400, 100), box(400, 700)]]; min_margin=0)
    @test_throws ArgumentError associate([0, 1], [[a[1], b[1]], [a[2], b[2]]]; max_distance=50)
    @test_throws ArgumentError associate([0, 1], [[a[1], b[1]], [a[2], b[2]]]; min_margin=2000)
    for (ids, pairs) in ((Int[], []), ([0], []), ([0], [[a[1]]]),
        ([0, 0], [[a[1], b[1]], [a[2], b[2]]]), ([-1], [[a[1], b[1]]]),
        ([0.0], [[a[1], b[1]]]), ([false], [[a[1], b[1]]]),
        ([0], [[(-1, 0, 10, 20), b[1]]]), ([0], [[(0, 0, 1001, 20), b[1]]]),
        ([0], [[(20, 0, 10, 20), b[1]]]), ([0], [[(0, 0, 10, 0), b[1]]]),
        ([0], [[(0.0, 0.0, 10.0, 20.0), b[1]]]))
        @test_throws ArgumentError associate(ids, pairs)
    end
    for value in (NaN, Inf, -1, true)
        @test_throws ArgumentError associate([0], [[a[1], b[1]]]; max_distance=value)
        @test_throws ArgumentError associate([0], [[a[1], b[1]]]; min_margin=value)
    end
end
