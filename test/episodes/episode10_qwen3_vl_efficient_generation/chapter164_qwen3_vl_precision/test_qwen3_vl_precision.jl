using Test, LifeAI
using BFloat16s: BFloat16

@testset "Float32 visual tower with BF16 decoder" begin
    f = _ch151_video_fixture()
    b = _ch151_video_fixture(; bf16=true)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    text = (type="text", text="Describe.")
    chats = [[(role="user", content=items)] for items in
             (Any[image, text], Any[video, text], Any[image, video, text])]
    args = (f.tower, b.parameters, f.tokenizer)
    opts = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
             max_new_tokens=4, stop_token_ids=Int[], capture_logits=true)
    @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; opts...)
    @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats; opts...)
    @test_throws ArgumentError generate_hf_qwen3_vl(b.tower, f.parameters, f.tokenizer, chats[1];
        opts..., allow_fp32_vision=true)
    @test f.tower.calls[] == b.tower.calls[] == 0
    for messages in chats
        mixed = generate_hf_qwen3_vl(args..., messages; opts..., allow_fp32_vision=true,
                                      cache=:static)
        @test eltype(mixed.cache.layers[1].keys) == BFloat16
        raw = f.tower.features[]
        @test eltype(raw.visual_embeddings) == Float32
        features = (; visual_embeddings=BFloat16.(raw.visual_embeddings),
                    deepstack=map(x -> BFloat16.(x), raw.deepstack))
        manual = generate_hf_qwen3_vl_tokens(b.parameters, mixed.prompt_ids, mixed.rope_layout;
            vision_features=features, allow_video=mixed.video_grid_thw !== nothing,
            max_new_tokens=4, stop_token_ids=Int[], capture_logits=true, cache=:static)
        @test mixed.generated_ids == manual.generated_ids
        @test isequal(mixed.trace, manual.trace)
        @test all(a.keys == e.keys && a.values == e.values for
                  (a, e) in zip(mixed.cache.layers, manual.cache.layers))
    end
    kwargs = (; opts..., strategy=:sample, temperature=0.8f0, top_k=5, top_p=0.9f0,
              capture_distribution=true, sample_uniforms=fill(0.53, 4, 3))
    a = generate_hf_qwen3_vl_batch(args..., chats; kwargs..., allow_fp32_vision=true)
    b1 = generate_hf_qwen3_vl_batch(args..., chats; kwargs..., allow_fp32_vision=true, cache=:static)
    @test all(isequal(x.trace, y.trace) for (x,y) in zip(a.results, b1.results))
    @test all(eltype(l.keys) === BFloat16 for l in b1.cache.layers)
    before = _ch159_snapshot(b1.cache)
    calls = f.tower.calls[]
    @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats; kwargs..., cache=b1.cache)
    @test _ch159_snapshot(b1.cache) == before
    @test f.tower.calls[] == calls
    z = generate_hf_qwen3_vl_batch(args..., chats; opts..., max_new_tokens=0,
        allow_fp32_vision=true, cache=b1.cache)
    @test isempty(z.cache)
    @test f.tower.calls[] == calls
    # Enabling the option on an already matched tower preserves default behavior.
    same = (b.tower, b.parameters, b.tokenizer)
    @test generate_hf_qwen3_vl(same..., chats[3]; opts...).trace ==
          generate_hf_qwen3_vl(same..., chats[3]; opts..., allow_fp32_vision=true).trace
end
