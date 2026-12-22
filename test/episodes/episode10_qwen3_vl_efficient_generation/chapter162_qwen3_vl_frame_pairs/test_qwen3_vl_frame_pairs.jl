using Test, LifeAI

@testset "Chapter 162 adjacent source frame pairs" begin
    sample(total; kwargs...) = qwen3_vl_sample_frame_indices(total;
        source_fps=12.0, target_fps=2.0, kwargs...)
    @test sample(24; min_frames=4, max_frames=4) ==
        sample(24; min_frames=4, max_frames=4, frame_sampling=:uniform)
    @test sample(24; min_frames=4, max_frames=4, frame_sampling=:adjacent_pairs) == [0, 1, 22, 23]
    @test sample(24; min_frames=6, max_frames=6, frame_sampling=:adjacent_pairs) == [0, 1, 11, 12, 22, 23]
    @test sample(10; min_frames=2, max_frames=2, frame_sampling=:adjacent_pairs) == [4, 5]
    @test sample(2; min_frames=2, max_frames=2, frame_sampling=:adjacent_pairs) == [0, 1]
    @test sample(11; min_frames=2, max_frames=2, frame_sampling=:adjacent_pairs) == [5, 6]
    @test sample(typemax(Int); min_frames=4, max_frames=4, frame_sampling=:adjacent_pairs) ==
        [0, 1, typemax(Int)-2, typemax(Int)-1]
    for total in (3, 5, 12, 25), n in (2, 4, 6)
        ids = sample(total; min_frames=n, max_frames=n, frame_sampling=:adjacent_pairs)
        @test issorted(ids) && all(>(0), diff(ids)) && first(ids) >= 0 && last(ids) < total
        @test all(ids[i + 1] == ids[i] + 1 for i in 1:2:length(ids))
    end
    @test_throws ArgumentError sample(24; frame_sampling=:unknown)
    @test_throws ArgumentError sample(24; frame_sampling=:adjacent_pairs, frame_factor=4)

    mktempdir() do dir
        fixture = _ch151_video_fixture()
        frames = [fill(UInt8(10 * t), 32, 32, 3) for t in 0:23]
        path = joinpath(dir, "frame_pairs.mp4")
        qwen3_vl_encode_video_file(path, frames; fps=12.0)
        # Compare against the same decoded container, avoiding codec rounding assumptions.
        all_frames = qwen3_vl_decode_video_file(path; target_fps=12.0, min_frames=24, max_frames=24)
        decoded = qwen3_vl_decode_video_file(path; target_fps=2.0,
            min_frames=4, max_frames=4, frame_sampling=:adjacent_pairs)
        @test decoded.frame_indices == [0, 1, 22, 23]
        @test decoded.frames == all_frames.frames[decoded.frame_indices .+ 1]
        @test decoded.source_fps == all_frames.source_fps
        processed = qwen3_vl_process_video(path; target_fps=2.0,
            min_frames=4, max_frames=4, frame_sampling=:adjacent_pairs, spec=fixture.video_processor)
        reference = qwen3_vl_process_video(decoded; spec=fixture.video_processor)
        @test processed.pixel_values == reference.pixel_values
        @test processed.grid_thw == reference.grid_thw
        @test processed.timestamps == reference.timestamps
        @test processed.timestamps ≈ [0.5 / 12, 22.5 / 12]
        @test_throws ArgumentError qwen3_vl_process_video(path;
            frame_sampling=:adjacent_pairs, frame_indices=decoded.frame_indices)
        @test_throws ArgumentError qwen3_vl_decode_video_file(path;
            frame_sampling=:adjacent_pairs, max_decoded_bytes=23 * 32 * 32 * 3)
        if Sys.isunix()
            probe = joinpath(dir, "estimate")
            write(probe, """#!/bin/sh
printf '%s' '{"streams":[{"width":32,"height":32,"avg_frame_rate":"12/1","nb_frames":"28"}]}'
""")
            chmod(probe, 0o755)
            retried = qwen3_vl_decode_video_file(path; ffprobe_path=probe,
                target_fps=2.0, min_frames=4, max_frames=4, frame_sampling=:adjacent_pairs)
            @test retried.frame_indices == decoded.frame_indices
            @test retried.frames == decoded.frames
        end
        @test_throws ArgumentError qwen3_vl_decode_video_file(path;
            frame_sampling=:adjacent_pairs, max_file_bytes=1)
        @test_throws ArgumentError qwen3_vl_decode_video_file(path;
            frame_sampling=:adjacent_pairs, max_decoded_bytes=1)
        for input in (decoded.frames, decoded, cat(decoded.frames...; dims=4))
            @test_throws ArgumentError qwen3_vl_process_video(input;
                frame_sampling=:adjacent_pairs, spec=fixture.video_processor)
        end
        chats(value; strategy=:adjacent_pairs) = [(role="user", content=Any[
            (type="video", video=value, target_fps=2.0, min_frames=4, max_frames=4,
                frame_sampling=strategy), (type="text", text="What changes?")])]
        cache = init_qwen3_vl_static_kv_cache(fixture.parameters; capacity=256)
        storage = [(l.keys, l.values) for l in cache.layers]
        run(messages; cache=:dynamic) = generate_hf_qwen3_vl(fixture.tower,
            fixture.parameters, fixture.tokenizer, messages; cache,
            max_new_tokens=3, stop_token_ids=Int[], capture_logits=true,
            processor_spec=fixture.processor, video_processor_spec=fixture.video_processor)
        dynamic = run(chats(path))
        for strategy in (:adjacent_pairs, "adjacent_pairs")
            reused = run(chats(path; strategy); cache)
            @test reused.generated_ids == dynamic.generated_ids
            @test [t.logits for t in reused.trace] == [t.logits for t in dynamic.trace]
            @test all(l.keys === k && l.values === v for (l, (k, v)) in zip(cache.layers, storage))
        end
        before = (; position=cache.position, rope_delta=cache.rope_delta,
            keys=[copy(l.keys) for l in cache.layers], values=[copy(l.values) for l in cache.layers])
        calls = fixture.tower.calls[]
        for messages in (chats(path; strategy=:unknown), chats(decoded.frames), chats(decoded))
            @test_throws ArgumentError run(messages; cache)
            @test fixture.tower.calls[] == calls
            @test cache.position == before.position && cache.rope_delta == before.rope_delta
            @test isequal([l.keys for l in cache.layers], before.keys)
            @test isequal([l.values for l in cache.layers], before.values)
        end
    end
end
