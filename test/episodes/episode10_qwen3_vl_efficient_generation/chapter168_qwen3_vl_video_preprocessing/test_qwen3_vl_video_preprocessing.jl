using Test, LifeAI
using Random: Xoshiro

# A tensor permutation gives an independent reference for the scalar packing
# order. Keep the intermediate CHW frames here, outside the measured path.
function _ch168_reference(rgb, spec)
    h, w = qwen3_vl_video_smart_resize(length(rgb), size(first(rgb), 1),
        size(first(rgb), 2); spec)
    p, m, tp = spec.patch_size, spec.merge_size, spec.temporal_patch_size
    normalized = map(rgb) do frame
        resized = LifeAI._qwen3_vl_resize_bicubic(frame, h, w)
        [(Float32(resized[i, j, c]) - 255f0 * spec.image_mean[c]) /
            (255f0 * spec.image_std[c]) for c in 1:3, i in 1:h, j in 1:w]
    end
    padded = vcat(normalized, fill(last(normalized), mod(-length(normalized), tp)))
    blocks = reshape(stack(padded), 3, p, m, h ÷ (p*m), p, m, w ÷ (p*m), tp, :)
    expected = reshape(permutedims(blocks, (5, 2, 8, 1, 6, 3, 7, 4, 9)), 3*p*p*tp, :)
    return normalized, expected
end

@testset "Video preprocessing preserves pixel order and source timing" begin
    rng = Xoshiro(168)
    default = qwen3_vl_video_processor_spec()
    custom = Qwen3VLProcessorSpec(default.preprocessor_config_sha256,
        default.processor_class, default.image_processor_type, 1024, 1_000_000,
        8, 3, 2, (0.1f0, 0.3f0, 0.7f0), (0.2f0, 0.4f0, 0.6f0))
    for (spec, h, w, n) in ((default, 64, 96, 4), (default, 75, 89, 5),
                            (custom, 48, 51, 4), (custom, 43, 64, 6))
        rgb = [rand(rng, UInt8, h, w, 3) for _ in 1:n]
        ids = collect(0:3:3(n - 1))
        normalized, expected = _ch168_reference(rgb, spec)
        @test qwen3_vl_patchify_video(normalized; spec) == expected
        @test qwen3_vl_patchify_video([Float64.(f) for f in normalized]; spec) == expected
        hwct = stack(rgb)
        for (frames, layout) in ((rgb, :auto), (Tuple(rgb), :hwc), (hwct, :hwct),
                                 (permutedims(hwct, (4, 1, 2, 3)), :thwc),
                                 (permutedims(hwct, (4, 3, 1, 2)), :tchw),
                                 ([permutedims(f, (3, 1, 2)) for f in rgb], :chw))
            out = qwen3_vl_process_video(frames; spec, layout, frame_indices=ids, fps=12)
            @test reinterpret(UInt32, out.pixel_values) == reinterpret(UInt32, expected)
            @test Tuple(out.grid_thw) == qwen3_vl_video_grid(n, h, w; spec)
            @test out.frame_indices == ids
            tp = spec.temporal_patch_size
            @test out.timestamps == [(ids[i] + ids[min(n, i + tp - 1)]) / 24 for i in 1:tp:n]
        end
        @test stack(rgb) == hwct
    end
    @test qwen3_vl_video_timestamps([0, 4], 2; merge_size=typemax(Int)) == [1.0]
    @test_throws DimensionMismatch qwen3_vl_process_video([
        zeros(UInt8, 64, 73, 3), zeros(UInt8, 64, 72, 3)])
    @test_throws DimensionMismatch qwen3_vl_process_video(zeros(UInt8, 2, 32, 32, 4); layout=:thwc)
    @test_throws ArgumentError qwen3_vl_patchify_video([zeros(Float32, 3, 32, 32),
        fill(Float32(NaN), 3, 32, 32)])
end

@testset "Video preprocessing reuses frame-sized scratch" begin
    for h in (96, 89)
        frames = [fill(UInt8(i), h, 128, 3) for i in 1:32]
        out = qwen3_vl_process_video(frames)
        bytes = @allocated qwen3_vl_process_video(frames)
        # Allow tables, frame buffers and metadata, but no full RGB copy.
        @test bytes < sizeof(out.pixel_values) + 512 * 1024
    end
end
