using Test, LifeAI
using BFloat16s: BFloat16

# Stable full sorting is independent of the order in which the pruned
# traversal visits siblings. Each occurrence of a duplicate keeps its index.
function _ch202_vl_compare(top, full, k)
    field = full.ranking === :sum ? :logprob : :mean_logprob
    order = sortperm([getproperty(row, field) for row in full.results]; rev=true)
    expected = order[1:k]
    @test top.indices == expected
    @test top.results == full.results[expected]
    @test top.prompt_ids == full.prompt_ids
    @test top.ranking === full.ranking
    @test 0 <= top.decode_steps <= full.decode_steps
end

@testset "Chapter 202 — top visual candidates preserve ties and duplicates" begin
    model = _ch158_convert(_ch45_tiny_text_parameters(), BFloat16)
    tied = merge(model, (; final_norm=zero.(model.final_norm)))
    (; input_ids, rope_layout, vision_features) = _ch158_convert(_ch45_tiny_prefill_inputs(), BFloat16)
    paths = [[5, 3, 1], [2], [4, 5, 6], [2], [4, 5], [1], [5, 3, 1]]
    for cache in (:dynamic, :static)
        prompt = prepare_hf_qwen3_vl_token_scoring(tied, input_ids, rope_layout;
            max_candidate_tokens=3, vision_features, cache)
        for ranking in (:sum, :mean)
            full = score_hf_continuations(prompt, paths; ranking)
            top = top_hf_continuations(prompt, paths; k=2, ranking)
            _ch202_vl_compare(top, full, 2)
            @test top.indices == (ranking === :sum ? [2, 4] : [1, 2])
            @test top.results[1].token_ids !== top.results[2].token_ids
            @test top.results[1].token_logprobs !== top.results[2].token_logprobs
            empty!(top.prompt_ids)
            empty!(top.indices)
            empty!(top.results[1].token_ids)
            fill!(top.results[1].token_logprobs, NaN)
            @test score_hf_continuations(prompt, paths; ranking) == full
        end
        singles = [[9], [1], [9]]
        top = top_hf_continuations(prompt, singles)
        @test top.indices == [1]
        @test top.decode_steps == 0
        # Every path must be validated even if it cannot enter the top k.
        @test_throws ArgumentError top_hf_continuations(prompt, [[1], [2, 3, 4, 5]])
        @test_throws ArgumentError top_hf_continuations(prompt, [[1], [2, 0]])
        @test_throws ArgumentError top_hf_continuations(prompt, ["A"])
        @test top_hf_continuations(prompt, paths).indices == [2]
    end
end

@testset "Chapter 202 — actual decode count and static branch isolation" begin
    p = _ch45_tiny_text_parameters()
    (; input_ids, rope_layout, vision_features) = _ch45_tiny_prefill_inputs()
    args = (p, input_ids, rope_layout)
    limit = 6
    capacity = length(input_ids) + limit - 1
    cache = init_qwen3_vl_static_kv_cache(p; capacity)
    prefill, _ = hf_qwen3_vl_text_prefill_static(args...; vision_features, cache)
    advance, root = LifeAI._qwen3_vl_scoring_decoder(p, cache)
    calls, rewinds = Ref(0), Ref(0)
    function counted(id, position)
        calls[] += 1
        if position < cache.position
            rewinds[] += 1
            for layer in cache.layers, storage in (layer.keys, layer.values)
                fill!(view(storage, :, :, (position + 1):capacity, :), NaN32)
            end
        end
        return advance(id, position)
    end
    prompt = LifeAI._hf_scoring_prompt(
        counted, input_ids, nothing, p.spec.vocab_size, limit, prefill.logits, root)

    # A complete one-token winner dominates every extension of a strictly
    # weaker initial token under summed log probabilities.
    firsts = score_hf_continuations(prompt, [[i] for i in 1:p.spec.vocab_size])
    ordered = sortperm([r.logprob for r in firsts.results]; rev=true)
    a, b, c = ordered[1], ordered[end], ordered[end - 1]
    paths = [[a], [b, 3, 1, 4, 6, 7], [b, 3, 9, 2], [c, 5], [c, 5, 3, 1]]
    for (ranking, k) in ((:sum, 1), (:mean, 3), (:sum, length(paths)), (:mean, 1), (:sum, 1))
        full = score_hf_qwen3_vl_tokens(args..., paths; vision_features, ranking)
        before = calls[]
        top = top_hf_continuations(prompt, paths; k, ranking)
        @test top.decode_steps == calls[] - before
        _ch202_vl_compare(top, full, k)
        if ranking === :sum && k == 1
            @test top.indices == [1]
            @test top.decode_steps == 0 < full.decode_steps
        end
    end
    @test rewinds[] > 0
    @test cache.rope_delta == only(rope_layout.rope_deltas)
end

@testset "Chapter 202 — rank new replies after one image and video prefill" begin
    f = _ch151_video_fixture()
    messages = [(role="user", content=Any[
        (type="image", image=f.second_image),
        (type="video", video=f.frames, fps=2.0),
        (type="text", text="What changed?")])]
    replies = ["A", "AB", "A你", "X", "XY", "A", "XYZZY"]
    paths = [encode(f.tokenizer, s; add_special_tokens=false) for s in replies]
    for cache in (:dynamic, :static)
        before = f.tower.calls[]
        prompt = prepare_hf_qwen3_vl_scoring(f.tower, f.parameters, f.tokenizer, messages;
            max_candidate_tokens=maximum(length, paths), cache, processor_spec=f.processor,
            video_processor_spec=f.video_processor, add_vision_id=true)
        @test f.tower.calls[] == before + 1
        for bad in (false, 0, length(paths) + 1)
            @test_throws ArgumentError top_hf_continuations(prompt, replies; k=bad)
        end
        for ranking in (:sum, :mean)
            full = score_hf_continuations(prompt, paths; ranking)
            for k in (1, 3, length(paths))
                top = top_hf_continuations(prompt, replies; k, ranking)
                _ch202_vl_compare(top, full, k)
            end
            reversed = score_hf_continuations(prompt, reverse(replies); ranking)
            top = top_hf_continuations(prompt, reverse(paths); k=2, ranking)
            _ch202_vl_compare(top, reversed, 2)
        end
        @test f.tower.calls[] == before + 1
    end
end
