# Use the same script against two checkouts with --project=/path/to/checkout.
# Excludes frame generation, video decoding, the vision tower and device I/O.
using LifeAI, Random, SHA, Statistics

function video_cpu_benchmark()
    println("Julia ", VERSION, " CPU=", Sys.CPU_NAME)
    for (n, h, w) in ((32, 96, 128), (128, 96, 128), (32, 89, 132))
        rng = Xoshiro(168)
        frames = [rand(rng, UInt8, h, w, 3) for _ in 1:n]
        warm = qwen3_vl_process_video(frames)
        expected = reinterpret(UInt8, vec(warm.pixel_values))
        GC.gc()
        samples = map(1:7) do _
            timed = @timed qwen3_vl_process_video(frames)
            @assert reinterpret(UInt8, vec(timed.value.pixel_values)) == expected
            (; timed.time, timed.bytes)
        end
        println(n, "x", h, "x", w, " -> ", warm.resized_size,
            " output_bytes=", length(expected),
            " median_bytes=", Int(median(s.bytes for s in samples)),
            " median_ms=", round(1000 * median(s.time for s in samples); digits=3),
            " sha256=", bytes2hex(sha256(expected)))
    end
end

video_cpu_benchmark()
