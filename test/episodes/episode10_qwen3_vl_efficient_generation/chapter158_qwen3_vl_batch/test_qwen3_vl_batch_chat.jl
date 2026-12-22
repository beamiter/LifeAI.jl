using Test, LifeAI

@testset "Qwen3-VL batched image, video, and mixed chats" begin
    for bf16 in (false, true)
        f = _ch151_video_fixture(; bf16)
        image = (type="image", image=f.first_image)
        video = (type="video", video=f.frames, fps=2.0)
        text = (type="text", text="Describe.")
        chats = [[(role="user", content=items)] for items in
                 (Any[image, text], Any[video, text], Any[video, text, image])]
        args = (f.tower, f.parameters, f.tokenizer)
        options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
                   stop_token_ids=Int[], capture_logits=true)
        batch = generate_hf_qwen3_vl_batch(args..., chats; options..., max_new_tokens=3)
        @test f.tower.calls[] == 1
        @test batch.batch_size == 3
        @test length(unique(batch.prompt_lengths)) == 3
        @test vec(sum(batch.attention_mask; dims=1)) == batch.prompt_lengths
        @test all(layer -> size(layer.keys, 3) == maximum(batch.prompt_lengths) + 2,
                  batch.cache_layers)
        @test vec(sum(batch.cache_mask; dims=1)) == batch.prompt_lengths .+ 2
        different_pad = generate_hf_qwen3_vl_batch(args..., chats;
            options..., max_new_tokens=3, pad_token_id=2)
        reversed = generate_hf_qwen3_vl_batch(args..., reverse(chats);
            options..., max_new_tokens=3, pad_token_id=2)
        for i in eachindex(chats)
            single = generate_hf_qwen3_vl(args..., chats[i]; options..., max_new_tokens=3)
            actual = batch.results[i]
            other = reversed.results[end + 1 - i]
            @test actual.prompt_ids == single.prompt_ids
            @test actual.generated_ids == single.generated_ids == other.generated_ids
            @test actual.completion == single.completion
            @test actual.text == single.text
            @test actual.rope_layout.position_ids == single.rope_layout.position_ids
            @test actual.image_grid_thw == single.image_grid_thw
            @test actual.video_grid_thw == single.video_grid_thw
            @test actual.video_timestamps == single.video_timestamps
            for step in 1:3
                logits = actual.trace[step].logits
                @test all(isfinite, logits)
                @test logits == different_pad.results[i].trace[step].logits
                # Reordering changes the column offsets of GEMM operands.
                @test maximum(abs, logits .- other.trace[step].logits) <= 2f-6
                @test Float32.(logits) ≈ Float32.(single.trace[step].logits) atol=(bf16 ? 2f-3 : 2f-6)
            end
        end
        calls = f.tower.calls[]
        empty = generate_hf_qwen3_vl_batch(args..., chats; options..., max_new_tokens=0)
        @test all(r -> isempty(r.completion) && isempty(r.generated_ids), empty.results)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., []; options...)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats; options...,
            max_prefill_tokens=maximum(batch.prompt_lengths) - 1)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats; options..., pad_token_id=0)
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., [chats[1], []]; options...)
        @test f.tower.calls[] == calls
    end
end
