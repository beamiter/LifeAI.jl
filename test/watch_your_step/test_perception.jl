using Test

@testset "Watch Your Step official G1 foothold state" begin
    velocities = (Float32[1, 2, 3], (4, 5, 6))
    projected_gravity = Float32[7, 8, 9]
    velocity_command = Float32[10, 11, 12]
    position_rel = Float32.(13:41)
    velocity_rel = Float32.(42:70)
    @test foothold_state(velocities..., projected_gravity, velocity_command,
                         position_rel, velocity_rel) == Float32.(1:70)
    @test_throws DimensionMismatch foothold_state(velocities..., projected_gravity, velocity_command,
                                                  position_rel[1:28], velocity_rel)
    @test_throws ArgumentError foothold_state(velocities..., (0, NaN, -1), velocity_command,
                                               position_rel, velocity_rel)
end

@testset "Watch Your Step official ray and patch ordering" begin
    heights = [100y + x for x in 0:4, y in 0:2]
    pose = (root_pos_w=(0.0, 0.0, 1.0), root_quat_w=(1.0, 0.0, 0.0, 0.0),
            sensor_pos_w=(0.0, 0.0, 1.0), sensor_quat_w=(1.0, 0.0, 0.0, 0.0))
    geometry = (scan_resolution=1.0, scan_size=(4.0, 2.0), patch_size=3)
    predictions = [-1.5, -0.5, 0.5, 0.5]
    # (0.5, 0.5) rounds to (0, 0), whereas (2.5, 1.5) rounds to (2, 2).
    # The corner repeats clamped rays and each patch advances Y fastest.
    expected = vcat(predictions[1:2], 0.5 .- [0, 0, 100, 0, 0, 100, 1, 1, 101],
                    predictions[3:4], 0.5 .- [101, 201, 201, 102, 202, 202, 103, 203, 203])
    @test foothold_scan(predictions, vec(heights); pose..., geometry...) == expected
    @test foothold_scan([-1.5 -0.5; 0.5 0.5], heights; pose..., geometry...) == expected
    @test foothold_scan(predictions, heights; pose..., scan_resolution=1.0,
                       scan_size=(4.0, 2.0), patch_size=2) ==
        vcat(predictions[1:2], fill(0.5, 4), predictions[3:4], 0.5 .- [101, 201, 102, 202])
end

@testset "Watch Your Step transforms and measured drift" begin
    hits = [100y + x for x in 0:4, y in 0:4]
    right_angle = (sqrt(0.5), 0.0, 0.0, sqrt(0.5))
    pose = (root_pos_w=(0.5, 0.0, 1.0), root_quat_w=right_angle,
            sensor_pos_w=(0.0, 0.0, 1.0), sensor_quat_w=right_angle)
    geometry = (scan_resolution=1.0, scan_size=(4.0, 4.0), patch_size=1)
    predictions = (0.0, 0.0, 1.0, 1.0)
    @test foothold_scan(predictions, hits; pose..., geometry..., xy_drift=(0.0, 0.5), z_drift=0.25) ==
        [0.0, 0.0, 0.75 - 202, 1.0, 1.0, 0.75 - 303]
    rotated = merge(pose, (root_pos_w=(0.0, 0.0, 1.0), sensor_quat_w=(1.0, 0.0, 0.0, 0.0)))
    @test foothold_scan((1.0, 0.0, 0.0, 1.0), hits; rotated..., geometry...) ==
        [1.0, 0.0, 0.5 - 302, 0.0, 1.0, 0.5 - 201]
    tilted = merge(rotated, (root_quat_w=(sqrt(0.5), sqrt(0.5), 0.0, 0.0),
                            sensor_quat_w=(sqrt(0.5), 0.0, sqrt(0.5), 0.0)))
    @test foothold_scan((0.0, 1.0, 1.0, 0.0), hits; tilted..., geometry...) ==
        [0.0, 1.0, 0.5 - 201, 1.0, 0.0, 0.5 - 202]
end

@testset "Watch Your Step observations at simulator boundaries" begin
    pose = (root_pos_w=(0f0, 0f0, 1f0), root_quat_w=(1f0, 0f0, 0f0, 0f0),
            sensor_pos_w=(0f0, 0f0, 1f0), sensor_quat_w=(1f0, 0f0, 0f0, 0f0))
    hits = fill(0.25f0, 33, 21)
    predictions = Float32[0, 0, 0.05, 0]
    output = foothold_scan(predictions, hits; pose...)
    @test output isa Vector{Float32}
    @test output == vcat(predictions[1:2], fill(0.25f0, 49), predictions[3:4], fill(0.25f0, 49))

    hits[17, 11] = NaN32
    hits[17, 12] = Inf32
    hits[17, 10] = -Inf32
    output = foothold_scan(predictions, hits; pose..., z_drift=0.125f0)
    @test output[26:28] == fill(0.625f0, 3)
    @test output[25] == 0.375f0
    @test all(isfinite, output)
    @test output[1:2] == predictions[1:2] && output[52:53] == predictions[3:4]

    @test_throws DimensionMismatch foothold_scan(predictions, zeros(Float32, 21, 33); pose...)
    @test_throws DimensionMismatch foothold_scan(zeros(2, 3), hits; pose...)
    @test_throws ArgumentError foothold_scan(predictions, hits; pose..., scan_resolution=0)
    @test_throws ArgumentError foothold_scan(predictions, hits; pose..., patch_size=0)
    @test_throws ArgumentError foothold_scan(predictions, hits; pose..., xy_drift=(Inf32, 0f0))
    @test_throws ArgumentError foothold_scan(predictions, hits; merge(pose, (sensor_quat_w=(0, 0, 0, 0),))...)
end
