using Test, LifeAI
using BFloat16s: BFloat16

# Teacher force each path in a single, cache-free forward. The first
# candidate token is predicted at the last position of the visual prompt.
function _ch200_vl_reference(parameters, request, path)
    (; input_ids, rope_layout, vision_features) = request
    n = length(path) - 1
    coordinates = maximum(rope_layout.position_ids) .+ (1:n)
    layout = Qwen3VLRopeLayout(
        cat(rope_layout.position_ids, repeat(reshape(coordinates, 1, n, 1), 3, 1, 1); dims=2),
        rope_layout.rope_deltas,
        vcat(rope_layout.visual_mask, falses(n, 1)),
        vcat(rope_layout.attention_mask, trues(n, 1)),
    )
    full = hf_qwen3_vl_text_prefill(parameters, [input_ids; path[1:n]], layout;
        vision_features, logits_to_keep=length(path))
    return map(eachindex(path)) do i
        raw = Float64.(full.logits[:, i, 1])
        centered = raw .- maximum(raw)
        centered[path[i]] - log(sum(exp, centered))
    end
end

@testset "Chapter 200 — bounded Qwen3-VL scoring and sibling isolation" begin
    paths = [[5, 9, 2], [5], [5, 3, 6, 8], [1, 7, 3, 2, 4, 9], [5, 3],
             [5, 9, 1, 2], [6, 8], [5, 3, 6, 8]]
    p = _ch45_tiny_text_parameters()
    req = _ch45_tiny_prefill_inputs()
    (; input_ids, rope_layout, vision_features) = req
    args = (p, input_ids, rope_layout)
    dynamic = score_hf_qwen3_vl_tokens(args..., paths; vision_features, cache=:dynamic)
    static = score_hf_qwen3_vl_tokens(args..., paths; vision_features, cache=:static)
    @test static == dynamic
    @test static.decode_steps == length(Set(Tuple(path[1:i])
        for path in paths for i in 1:(length(path) - 1)))
    for (path, row) in zip(paths, static.results)
        @test row.token_logprobs ≈ _ch200_vl_reference(p, req, path) atol=2e-6
    end

    # Seed every abandoned K/V suffix with NaNs before processing its
    # sibling. Only the ancestor's prefix can participate in attention.
    prepared = LifeAI._hf_prepare_continuations(paths, p.spec.vocab_size)
    capacity = length(input_ids) + prepared.longest - 1
    cache = init_qwen3_vl_static_kv_cache(p; capacity)
    prefill, _ = hf_qwen3_vl_text_prefill_static(args...; vision_features, cache)
    advance, root = LifeAI._qwen3_vl_scoring_decoder(p, cache)
    rewinds = Int[]
    function poisoned(id, position)
        if position < cache.position
            push!(rewinds, position)
            for layer in cache.layers, storage in (layer.keys, layer.values)
                fill!(view(storage, :, :, (position + 1):capacity, :), NaN32)
            end
        end
        return advance(id, position)
    end
    @test LifeAI._hf_score_continuations(poisoned, input_ids, prepared,
        prefill.logits, root) == dynamic
    @test length(input_ids) in rewinds
    @test length(input_ids) + 1 in rewinds
    @test cache.rope_delta == only(rope_layout.rope_deltas)
    position = cache.position
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(args..., paths; vision_features, cache)
    @test cache.position == position

    bf = _ch158_convert(p, BFloat16)
    features = _ch158_convert(vision_features, BFloat16)
    score(mode) = score_hf_qwen3_vl_tokens(bf, input_ids, rope_layout, paths;
        vision_features=features, ranking=:mean, cache=mode)
    @test score(:static) == score(:dynamic)

    # Both the cache and the mRoPE horizon end at the last consumed token.
    edge = _ch159_text(p.spec.max_position_embeddings - 1)
    fill!(edge.input_ids, 1)
    boundary = (p, edge.input_ids, edge.rope_layout)
    @test score_hf_qwen3_vl_tokens(boundary..., [[2, 5], [3, 1]]; cache=:static) ==
        score_hf_qwen3_vl_tokens(boundary..., [[2, 5], [3, 1]])
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(boundary..., [[2, 5, 7]]; cache=:static)
    edge.rope_layout.position_ids .+= 1
    edge.rope_layout.rope_deltas .+= 1
    @test score_hf_qwen3_vl_tokens(boundary..., [[2], [3]]; cache=:static).decode_steps == 0
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(boundary..., [[2, 5]]; cache=:static)
end

@testset "Chapter 200 — static scoring of image and video replies" begin
    f = _ch151_video_fixture()
    messages = [(role="user", content=Any[
        (type="image", image=f.second_image),
        (type="video", video=f.frames, fps=2.0),
        (type="text", text="What changed?")])]
    replies = ["AB", "A", "A你", "XYY", "X", "AB"]
    score(cache; candidates=replies, ranking=:mean) = score_hf_qwen3_vl(
        f.tower, f.parameters, f.tokenizer, messages, candidates;
        cache, ranking, processor_spec=f.processor, video_processor_spec=f.video_processor)
    for bad in (:full, "static", nothing)
        @test_throws ArgumentError score(bad)
    end
    @test_throws ArgumentError score(:static; ranking=:bad)
    @test_throws ArgumentError score(:static; candidates=[""])
    @test_throws ArgumentError score(:static;
        candidates=[fill(1, f.parameters.spec.max_position_embeddings)])
    @test f.tower.calls[] == 0
    static = score(:static)
    @test f.tower.calls[] == 1
    @test static == score(:dynamic)
    @test f.tower.calls[] == 2
    @test score(:static; candidates=reverse(replies)).results == reverse(static.results)
    @test f.tower.calls[] == 3
end
