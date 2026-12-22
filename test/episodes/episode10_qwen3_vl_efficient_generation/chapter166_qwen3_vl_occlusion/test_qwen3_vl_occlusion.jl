using Test
module Chapter166Occlusion
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "qwen3_vl_occlusion.jl"))
end

@testset "Chapter 166 observation-only occlusion association" begin
    associate = Chapter166Occlusion.associate_occluded_pairs
    box(x, y=300) = (x, y, x + 20, y + 20)
    # Establish velocities before both targets disappear and cross on one lane.
    a = [box(100), box(200), nothing, nothing, box(500), box(600)]
    b = [box(700), box(600), nothing, nothing, box(300), box(200)]
    detections = [[b[1], a[1]], [a[2], b[2]], [], [], [b[5], a[5]], [a[6], b[6]]]
    result = associate(collect(0:5), detections)
    @test result.tracks == (a, b)
    @test Tuple.(result.assignments) == [(2, 1), (1, 2), (0, 0), (0, 0), (2, 1), (1, 2)]
    @test result.reacquired == ([4], [4])
    @test all(result.tracks[id][i] === nothing for id in 1:2, i in 3:4)
    # Prediction scales velocity by source-frame differences, not sample count.
    timed = associate([0, 2, 5, 8], [[box(100), box(800)], [box(200), box(700)],
        [box(550)], [box(400), box(500)]])
    @test timed.tracks == ([box(100), box(200), nothing, box(500)],
                          [box(800), box(700), box(550), box(400)])
    @test Tuple.(timed.assignments) == [(1, 2), (1, 2), (0, 1), (2, 1)]
    @test timed.reacquired == ([8], Int[])
    # Every output is either a supplied detection or an explicit missing value.
    for (i, assignment) in enumerate(result.assignments), id in 1:2
        index = assignment[id]
        @test index == 0 ? result.tracks[id][i] === nothing : result.tracks[id][i] == detections[i][index]
    end
    short = associate([10, 20, 30], [[box(100), box(700)], [], [box(700), box(100)]]; max_gap=1)
    @test short.reacquired == ([30], [30])
    @test_throws ArgumentError associate([0, 1], [[box(100), box(700)], [box(400)]])
    @test_throws ArgumentError associate([0, 1, 2], [[box(100), box(700)], [], []]; max_gap=1)
    @test_throws ArgumentError associate([0, 1], [[box(100), box(700)], [box(400), box(950)]]; max_distance=20)
    @test_throws ArgumentError associate([0], [[(0,0,100,100),(10,10,90,90)]])
    @test_throws ArgumentError associate([0], [[]])
    @test_throws ArgumentError associate([0], [[box(100)]])
    @test_throws ArgumentError associate([0], [[box(100), box(100)]])
    for (ids, frames) in ((Int[], []), ([0], []), ([-1], [[box(100), box(700)]]),
        ([0, 0], [[box(100), box(700)], []]), ([2, 1], [[box(100), box(700)], []]),
        ([false], [[box(100), box(700)]]), ([0.0], [[box(100), box(700)]]),
        ([0], [[box(100), box(700), box(400)]]),
        ([0], [[(-1, 0, 10, 20), box(700)]]),
        ([0], [[(0, 0, 1001, 20), box(700)]]),
        ([0], [[(20, 0, 10, 20), box(700)]]),
        ([0], [[(0.0, 0.0, 10.0, 20.0), box(700)]]))
        @test_throws ArgumentError associate(ids, frames)
    end
    for kwargs in ((;max_gap=-1), (;max_gap=true), (;max_gap=1.5),
        (;max_distance=NaN), (;max_distance=Inf), (;max_distance=-1),
        (;min_margin=NaN), (;min_margin=-1))
        @test_throws ArgumentError associate([0], [[box(100), box(700)]]; kwargs...)
    end
end

@testset "Chapter 166 fixed-scale outlier filtering" begin
    associate = Chapter166Occlusion.associate_occluded_pairs
    a, b, invalid = (100,200,210,320), (600,200,710,320), (0,0,1000,1000)
    data = [[a,b], [invalid,b], [invalid], [a,b]]
    out = associate([0,1,2,3], data; max_area_ratio=4)
    @test out.assignments == [(1,2),(0,2),(0,0),(1,2)]
    @test out.discarded == [Int[],[1],[1],Int[]]
    @test out.tracks == ([a,nothing,nothing,a],[b,b,nothing,b])
    @test out.reacquired == ([3],[3])
    @test_throws ArgumentError associate([0,1,2,3], data; max_area_ratio=4, max_gap=1)
    for value in (true, 0, 0.5, Inf, NaN)
        @test_throws ArgumentError associate([0,1,2,3], data; max_area_ratio=value)
    end
end
