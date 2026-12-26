using Test, LifeAI
using BFloat16s: BFloat16

# An exhaustive report supplies independent references for both ranking and
# abstention. Deduplicate token paths after a stable sort to retain the first
# input position even when the same reply was supplied as text and as IDs.
function _ch203_vl_decision(prompt, candidates; ranking=:sum, min_margin=0)
    full = score_hf_continuations(prompt, candidates; ranking)
    consensus = continuation_consensus([full]; min_margin)
    field = ranking === :sum ? :logprob : :mean_logprob
    order = sortperm(full.results; by=row -> getproperty(row, field), rev=true)
    indices = unique(i -> full.results[i].token_ids, order)[1:2]
    choice = decide_hf_continuation(prompt, candidates; ranking, min_margin)
    @test choice.indices == indices
    @test choice.results == full.results[indices]
    @test choice.prompt_ids == full.prompt_ids
    @test choice.ranking === ranking
    @test choice.margin == only(consensus.margins)
    @test choice.reason === consensus.reason
    @test choice.best_index === consensus.best_index
    @test 0 <= choice.decode_steps <= full.decode_steps
    return choice
end

@testset "Chapter 203 — BF16 visual decisions at the margin boundary" begin
    model = _ch158_convert(_ch45_tiny_text_parameters(), BFloat16)
    tied = merge(model, (; final_norm=zero.(model.final_norm)))
    (; input_ids, rope_layout, vision_features) = _ch158_convert(_ch45_tiny_prefill_inputs(), BFloat16)
    paths = [[8, 7, 1], [8, 7], [9], [9], [8, 7], [2, 1, 3]]
    for cache in (:dynamic, :static)
        prompt = prepare_hf_qwen3_vl_token_scoring(tied, input_ids, rope_layout;
            max_candidate_tokens=3, vision_features, cache)
        # The two shortest occurrences are duplicates. The second distinct
        # candidate has two tokens and is also a prefix of a longer reply.
        best = _ch203_vl_decision(prompt, paths)
        @test best.indices == [3, 2]
        @test best.best_index == 3
        @test best.margin > 0
        exact = _ch203_vl_decision(prompt, paths; min_margin=best.margin)
        @test exact.reason === :accepted
        strict = _ch203_vl_decision(prompt, paths; min_margin=nextfloat(best.margin))
        @test strict.reason === :low_margin
        @test strict.best_index === nothing

        # Every token is equiprobable, so the two distinct earliest replies
        # tie under mean scoring regardless of length or the required margin.
        tie = _ch203_vl_decision(prompt, paths; ranking=:mean, min_margin=1)
        @test tie.indices == [1, 2]
        @test tie.reason === :tie
        @test tie.best_index === nothing
        @test iszero(tie.margin)
        @test_throws ArgumentError decide_hf_continuation(prompt, [[1], [1]])
        @test_throws ArgumentError decide_hf_continuation(prompt, [[1], [2], fill(3, 4)])
        @test_throws ArgumentError decide_hf_continuation(prompt, paths; min_margin=-1)
        @test decide_hf_continuation(prompt, paths) == best
    end
end

@testset "Chapter 203 — repeated image and video decisions after one prefill" begin
    f = _ch151_video_fixture()
    messages = [(role="user", content=Any[
        (type="image", image=f.first_image),
        (type="video", video=f.frames, fps=2.0),
        (type="text", text="What changed?")])]
    ids(s) = encode(f.tokenizer, s; add_special_tokens=false)
    labels = Any["A你", "AB", "A", ids("A"), "AB", "XYZ", ids("A你")]
    prompts = HFScoringPrompt[]
    for cache in (:dynamic, :static)
        before = f.tower.calls[]
        prompt = prepare_hf_qwen3_vl_scoring(f.tower, f.parameters, f.tokenizer, messages;
            max_candidate_tokens=4, cache, processor_spec=f.processor,
            video_processor_spec=f.video_processor, add_vision_id=(cache === :static))
        push!(prompts, prompt)
        @test f.tower.calls[] == before + 1
        @test_throws ArgumentError decide_hf_continuation(prompt, Any["A", ids("A")])
        choice = _ch203_vl_decision(prompt, labels)
        empty!(choice.prompt_ids)
        empty!(choice.indices)
        empty!(choice.results[1].token_ids)
        fill!(choice.results[1].token_logprobs, NaN)
        _ch203_vl_decision(prompt, reverse(labels); ranking=:mean)
        singles = _ch203_vl_decision(prompt, ["B", "B", "A"])
        @test singles.decode_steps == 0
        _ch203_vl_decision(prompt, labels)
        @test f.tower.calls[] == before + 1
    end

    # Check agreement with and without numbered visual placeholders. Neither
    # presentation of the same media should need a new vision pass.
    before = f.tower.calls[]
    full = [score_hf_continuations(p, labels; ranking=:mean) for p in prompts]
    expected = continuation_consensus(full)
    joint = decide_hf_continuation(prompts, labels; ranking=:mean)
    @test joint.best_index === expected.best_index
    @test joint.reason === expected.reason
    @test joint.winners == expected.winners
    @test joint.margins == expected.margins
    @test joint.decode_steps == sum(r -> r.decode_steps, joint.reports)
    @test [r.prompt_ids for r in joint.reports] == [r.prompt_ids for r in full]
    @test joint.reports[1].results[1].token_ids !== joint.reports[2].results[1].token_ids
    @test f.tower.calls[] == before
end
