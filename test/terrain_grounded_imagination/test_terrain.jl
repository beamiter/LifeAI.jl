using Statistics: std
import Zygote

@testset "TGI heightfield queries" begin
    map = HeightMap(Float32[1 3 5; 2 5 8; 3 7 11], (-1, 2), 0.5;
        lava=Float32[0 0 0; 1 1 1; 1 1 1])
    point = Float32[-0.875, 2.125]
    @test terrain_height(map, point) ≈ 1.8125f0
    @test only(Zygote.gradient(x -> terrain_height(map, x), point)) ≈ Float32[2.5, 4.5]
    @test terrain_height_nearest(map, point) == 1f0
    @test terrain_lava(map, point) ≈ 0.25f0
    @test terrain_support(map, point) == 1f0
    @test terrain_edge(map, point) == 0f0

    points = reshape(hcat(point, [-1, 2], [-0.5, 2.5], [4, 5]), 2, 2, 2)
    heights = terrain_height(map, points)
    @test size(heights) == (2, 2)
    @test heights ≈ Float32[1.8125 5; 1 10.993001] atol=1f-5
    @test only(Zygote.gradient(x -> terrain_height(map, x), Float32[4, 5])) == zeros(Float32, 2)
    @test_throws DimensionMismatch terrain_height(map, ones(Float32, 3, 2))
    @test_throws DimensionMismatch HeightMap(ones(2, 2); lava=ones(2, 3))
    @test_throws ArgumentError HeightMap(ones(1, 3))

    pit = zeros(Float32, 13, 11)
    pit[5:9, 4:8] .= -1
    lava = zeros(Float32, size(pit))
    lava[12, 9] = 1
    pit_map = HeightMap(pit, (0, 0), 0.1f0; lava)
    terrain = TerrainFeatures(pit_map)
    @test terrain_support(terrain.map, Float32[0.3, 0.5]) > 0.8f0
    @test terrain_support(terrain.map, Float32[0.5, 0.5]) < 0.25f0
    @test terrain_support(terrain.map, Float32[1.1, 0.8]) < 0.5f0
    @test terrain_edge(terrain.map, Float32[0.4, 0.5]) ≈ 1f0
    @test terrain_edge(terrain.map, Float32[0.1, 0.1]) == 0f0
    @test only(Zygote.gradient(x -> terrain_support(terrain.map, x), Float32[0.35, 0.5]))[1] < 0
end

@testset "TGI G1 terrain feature geometry and gradients" begin
    plane(x, y) = 0.2f0 * x - 0.1f0 * y + 0.08f0 * x * y
    coordinates = -2f0:0.25f0:2f0
    z = [plane(x, y) for x in coordinates, y in coordinates]
    terrain = TerrainFeatures(HeightMap(z, (-2, -2), 0.25f0))
    pelvis_p = Float32[0.12 -0.2; -0.17 0.1; 0.75 0.8]
    s = sqrt(0.5f0)
    pelvis_q = Float32[1 s; 0 0; 0 0; 0 s]
    foot_p = cat(Float32[0.25 -0.1; 0.1 -0.2; 0.16 0.14],
                 Float32[0.04 -0.3; 0.3 -0.3; 0.17 0.19]; dims=3)
    foot_q = cat(pelvis_q, reverse(pelvis_q; dims=2); dims=3)
    result = world_model_terrain(terrain, pelvis_p, pelvis_q, foot_p, foot_q)
    critic = critic_terrain_scan(terrain, pelvis_p, pelvis_q)
    contact = foot_contact_geometry(terrain, foot_p, foot_q)
    sole = sole_terrain_context(terrain, foot_p, foot_q)
    @test size(result.features) == (68, 2)
    @test size(critic) == (40, 2)
    @test size(contact.normal) == size(foot_p)
    @test contact.normal[3, :, :] == ones(Float32, 2, 2)
    @test iszero(contact.normal[1:2, :, :])
    @test contact.position === foot_p
    @test contact.quaternion === foot_q
    @test iszero(result.support_deficit)

    # Independent analytic height oracle, with the upstream X-outer/Y-inner
    # iteration order and a 90-degree yaw represented as an axis swap.
    samples(center, xs, ys, rotated) =
        [rotated ? plane(center[1] - y, center[2] + x) : plane(center[1] + x, center[2] + y)
         for x in xs for y in ys]
    for b in 1:2
        base = pelvis_p[:, b]
        ground = plane(base[1], base[2])
        base_scan = samples(base, range(-0.3, 0.9; length=7), range(-0.4, 0.4; length=5), b == 2)
        @test result.features[1:36, b] ≈ vcat(base[3] - ground, base_scan .- ground) atol=3f-7
        critic_scan = samples(base, range(-0.5, 0.9; length=8), range(-0.4, 0.4; length=5), b == 2)
        @test critic[:, b] ≈ base[3] .- critic_scan .- 0.75f0 atol=3f-7
        nearby = samples(base, range(-0.3, 0.3; length=5), range(-0.3, 0.3; length=5), b == 2)
        @test hole_margin(terrain, pelvis_p, pelvis_q)[1, b] ≈ base[3] - maximum(nearby)
        for f in 1:2
            foot = foot_p[:, f, b]
            sole_scan = samples(foot, range(-0.1, 0.1; length=5), range(-0.04, 0.04; length=3), f != b)
            ground = plane(foot[1], foot[2])
            @test result.features[36 + f, b] ≈ foot[3] - ground atol=3f-7
            @test result.features[(39 + 15(f - 1)):(38 + 15f), b] ≈ sole_scan .- ground atol=3f-7
            @test contact.gap[f, b] ≈ foot[3] - maximum(sole_scan) atol=3f-7
            @test sole.min_clearance[f, b] ≈ contact.gap[f, b] atol=3f-7
            @test result.roughness[f, b] ≈ std(sole_scan) atol=3f-7
        end
    end
    gradient = only(Zygote.gradient(p -> sum(world_model_terrain(terrain, p, pelvis_q, foot_p, foot_q).features[1, :]),
                                    pelvis_p))
    @test gradient ≈ vcat(-0.2f0 .- 0.08f0 .* pelvis_p[2:2, :],
                          0.1f0 .- 0.08f0 .* pelvis_p[1:1, :], ones(Float32, 1, 2)) atol=1f-6
    grad_feet = only(Zygote.gradient(p -> sum(foot_contact_geometry(terrain, p, foot_q).gap), foot_p))
    @test all(isfinite, grad_feet)
    @test grad_feet[3, :, :] ≈ ones(Float32, 2, 2)
    @test all(!iszero, grad_feet[1, :, :])

    flat = TerrainFeatures(HeightMap(zero.(z), (-2, -2), 0.25f0))
    flat_context = world_model_terrain(flat, pelvis_p, pelvis_q, foot_p, foot_q)
    @test iszero(flat_context.roughness)
    @test flat_context.unsupported ≈ fill(inv(1f0 + exp(3f0)), 2, 2)
    grad_flat = only(Zygote.gradient(p -> sum(world_model_terrain(flat, pelvis_p, pelvis_q, p, foot_q).roughness), foot_p))
    @test iszero(grad_flat)
end
