using Test, LifeAI
using BFloat16s: BFloat16

function _ch169_equal(actual, expected)
    for key in (:prompt_ids, :expanded_prompt, :video_timestamps,
                :image_grid_thw, :video_grid_thw, :original_image_sizes,
                :resized_image_sizes, :original_video_sizes, :resized_video_sizes,
                :generated_ids, :completion, :stop_reason, :trace)
        @test isequal(getproperty(actual, key), getproperty(expected, key))
    end
    @test actual.rope_layout.position_ids == expected.rope_layout.position_ids
end

@testset "Chapter 169 reusable image and video features" begin
    for (bf16, mixed) in ((false, false), (true, false), (false, true))
        f = _ch151_video_fixture(; bf16)
        decoder = mixed ? _ch151_video_fixture(; bf16=true).parameters : f.parameters
        args = (f.tower, decoder, f.tokenizer)
        specs = (; processor_spec=f.processor, video_processor_spec=f.video_processor)
        opts = (; specs..., max_new_tokens=3, allow_fp32_vision=mixed,
                capture_logits=true, stop_token_ids=Int[])
        image = (type="image", image=f.first_image)
        other = (type="image", image=f.second_image)
        video = (type="video", video=f.frames, fps=3.0, frame_indices=[0, 3, 7, 10])
        chat(items...; question="Describe.") = [(role="user",
            content=Any[items..., (type="text", text=question)])]
        saved_image = Qwen3VLPreparedMedia(f.tower, image; specs...)
        saved_video = Qwen3VLPreparedMedia(f.tower, video; specs...)
        @test f.tower.calls[] == 2
        @test !hasproperty(saved_video.features, :patch_hidden_state)
        @test saved_video.features.visual_embeddings === f.tower.features[].visual_embeddings
        @test !occursin("Float32[", sprint(show, saved_image))
        cached_i = (type="image", image=saved_image)
        cached_v = (type="video", video=saved_video)
        # Reusing a single item can borrow its feature matrices directly.
        just_video = generate_hf_qwen3_vl(args..., chat(video); opts...)
        calls = f.tower.calls[]
        _ch169_equal(generate_hf_qwen3_vl(args..., chat(cached_v); opts...), just_video)
        @test f.tower.calls[] == calls
        single = generate_hf_qwen3_vl(args..., chat(image, video); opts...)
        calls = f.tower.calls[]
        reused = generate_hf_qwen3_vl(args..., chat(cached_i, cached_v); opts..., cache=:static)
        @test f.tower.calls[] == calls
        _ch169_equal(reused, single)
        # A returned timestamp vector must never alias a future request.
        reused.video_timestamps[1][1] = 99.0
        next = generate_hf_qwen3_vl(args..., chat(cached_i, cached_v); opts..., cache=reused.cache)
        _ch169_equal(next, single)
        @test f.tower.calls[] == calls

        # Interleave freshly computed features with saved items across columns.
        raw = [chat(video, other, image), chat(image), chat(image, video, image; question="Color?")]
        partial = [chat(cached_v, other, cached_i), chat(image),
                   chat(cached_i, cached_v, image; question="Color?")]
        budgets = [2, 0, 3]
        sampling = (; opts..., max_new_tokens=budgets, strategy=:sample, top_k=8,
                    sample_uniforms=fill(0.37, 3, 3), capture_distribution=true)
        control = generate_hf_qwen3_vl_batch(args..., raw; sampling...)
        calls = f.tower.calls[]
        batch = generate_hf_qwen3_vl_batch(args..., partial; sampling..., cache=:static)
        @test f.tower.calls[] == calls + 1
        @test size(f.tower.features[].visual_embeddings, 2) == 3 # wide and narrow, in order
        @test batch.cache_mask == control.cache_mask
        foreach(_ch169_equal, batch.results, control.results)
        # Both active columns now use the same prepared sources in different orders.
        both = [chat(cached_v, cached_i), chat(cached_i, cached_v; question="Color?")]
        calls = f.tower.calls[]
        full = generate_hf_qwen3_vl_batch(args..., both; opts..., cache=batch.cache)
        @test f.tower.calls[] == calls
        baseline = generate_hf_qwen3_vl_batch(args...,
            [chat(video, image), chat(image, video; question="Color?")]; opts...)
        foreach(_ch169_equal, full.results, baseline.results)

        before = _ch159_snapshot(batch.cache)
        calls = f.tower.calls[]
        foreign = Qwen3VLPreparedMedia(_ch151_video_fixture(; bf16).tower, image; specs...)
        for invalid in ((type="video", video=saved_image), (type="image", image=saved_video),
                        (type="image", image=foreign), merge(cached_v, (; fps=24.0)),
                        merge(cached_v, (; frame_sampling=:uniform)), merge(cached_v, (; max_frames=8)))
            @test_throws ArgumentError generate_hf_qwen3_vl_batch(args...,
                [chat(other), chat(invalid)]; opts..., max_new_tokens=[3, 0], cache=batch.cache)
        end
        different = _ch147_rebuild(f.processor; image_mean=(0.2f0, 0.4f0, 0.5f0))
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., both;
            opts..., processor_spec=different, cache=batch.cache)
        @test_throws ArgumentError Qwen3VLPreparedMedia(f.tower, cached_v; specs...)
        @test_throws ArgumentError Qwen3VLPreparedMedia(f.tower,
            (type="image", image=f.first_image, video=f.frames); specs...)
        @test_throws DimensionMismatch Qwen3VLPreparedMedia(f.tower, image;
            processor_spec=_ch147_rebuild(f.processor; patch_size=8))
        @test f.tower.calls[] == calls
        @test isequal(_ch159_snapshot(batch.cache), before)
    end
end

@testset "Chapter 169 prepared features from a tiny vision transformer" begin
    spec = _ch147_rebuild(qwen3_vl_processor_spec(); patch_size=2, min_pixels=16, max_pixels=128)
    for T in (Float32, BFloat16)
        tower = _ch43_tiny_parameters(T)
        frames = [fill(UInt8(i), 4, 8, 3) for i in (3, 123, 250)]
        item = (type="video", video=frames, fps=2.0)
        saved = Qwen3VLPreparedMedia(tower, item; video_processor_spec=spec)
        original = qwen3_vl_process_video(frames; fps=2.0, spec)
        input = Qwen3VLVisionInput(T.(original.pixel_values), original.grid_thw; spec=tower.spec)
        expected = hf_qwen3_vl_vision_forward(tower, input)
        fill!(frames[1], 0xff)
        @test saved.grid == Tuple(original.grid_thw)
        @test saved.timestamps == Tuple(original.timestamps)
        @test saved.features.visual_embeddings == expected.visual_embeddings
        @test saved.features.deepstack == expected.deepstack
        # A mixed batch must not silently discard extra columns of fresh output.
        n = size(expected.visual_embeddings, 2)
        @test_throws DimensionMismatch LifeAI._qwen3_vl_merged_features(tower, expected, n - 1)
        stacks = expected.deepstack
        malformed = (; expected.visual_embeddings,
            deepstack=(stacks[1], hcat(stacks[2], stacks[2]), stacks[3]))
        @test_throws DimensionMismatch LifeAI._qwen3_vl_merged_features(tower, malformed, n)
        # The true vision tower treats each temporal slice independently.
        # Check a fresh image on either side of the saved video in one pass.
        left = (type="image", image=copy(first(frames)))
        right = (type="image", image=last(frames))
        function extract(middle)
            media = LifeAI._qwen3_vl_generation_media(((role="user", content=(left, middle, right)),))
            input = LifeAI._qwen3_vl_generation_process_media(media, spec, spec; vision_parameters=tower)
            return LifeAI._qwen3_vl_chat_features(tower, input, 1, (; embedding=tower.patch_weight))
        end
        ready = extract((type="video", video=saved))
        fill!(first(frames), 0x03)
        fresh = extract(item)
        @test ready.visual_embeddings ≈ fresh.visual_embeddings
        @test all(isapprox.(ready.deepstack, fresh.deepstack))
    end
end

@testset "Chapter 169 prepared clips outlive their source file" begin
    f = _ch151_video_fixture()
    specs = (; processor_spec=f.processor, video_processor_spec=f.video_processor)
    ask(video) = [(role="user", content=Any[video, (type="text", text="Motion?")])]
    generate(video) = generate_hf_qwen3_vl(f.tower, f.parameters, f.tokenizer, ask(video);
        specs..., max_new_tokens=2, stop_token_ids=Int[], capture_logits=true)
    path, clip, expected = mktempdir() do directory
        path = joinpath(directory, "clip.mp4")
        qwen3_vl_encode_video_file(path, vcat(f.frames, reverse(f.frames)); fps=4.0)
        original = (type="video", video=path, frame_sampling=:adjacent_pairs, max_frames=4)
        return path, Qwen3VLPreparedMedia(f.tower, original; specs...), generate(original)
    end
    @test !ispath(path)
    calls = f.tower.calls[]
    _ch169_equal(generate((type="video", video=clip)), expected)
    @test f.tower.calls[] == calls
end
