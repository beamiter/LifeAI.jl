using Test, LifeAI
using BFloat16s: BFloat16

@testset "Chapter 204 — fixed candidate IDs across visual token caches" begin
    p = _ch158_convert(_ch45_tiny_text_parameters(), BFloat16)
    (; input_ids, rope_layout, vision_features) = _ch158_convert(_ch45_tiny_prefill_inputs(), BFloat16)
    args = (p, input_ids, rope_layout)
    paths = [[4, 5, 6], [4], [8, 2], [4, 5, 6], [4, 5, 9]]
    source = deepcopy(paths)
    # The source vocabulary can include padding beyond the target model.
    plan = prepare_hf_candidates(source; vocab_size=64)
    empty!(source[1])
    reverse!(source)
    empty!(plan[1])
    @test plan isa HFCandidateSet
    @test length(plan) == length(paths)
    @test plan.longest == 3
    @test collect(plan) == paths
    outside = prepare_hf_candidates([[2], [3, p.spec.vocab_size + 1]]; vocab_size=64)
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(args..., outside; vision_features)
    for cache in (:dynamic, :static)
        prompt = prepare_hf_qwen3_vl_token_scoring(args...;
            vision_features, cache, max_candidate_tokens=plan.longest)
        @test_throws ArgumentError prepare_hf_candidates(prompt, [[1, 2, 3, 4]])
        @test_throws ArgumentError top_hf_continuations(prompt, outside)
        for (ranking, k) in ((:sum, 2), (:mean, length(plan)))
            expected = score_hf_qwen3_vl_tokens(args..., paths; vision_features, cache, ranking)
            @test score_hf_qwen3_vl_tokens(args..., plan; vision_features, cache, ranking) == expected
            full = score_hf_continuations(prompt, plan; ranking)
            @test full == expected
            empty!(full.results[1].token_ids)
            @test full.results[4].token_ids == paths[4]
            top = top_hf_continuations(prompt, plan; ranking, k)
            @test top == top_hf_continuations(prompt, paths; ranking, k)
            empty!(top.results[1].token_ids)
            fill!(top.results[1].token_logprobs, NaN)
            @test decide_hf_continuation(prompt, plan; ranking) ==
                  decide_hf_continuation(prompt, paths; ranking)
            @test score_hf_continuations(prompt, plan; ranking) == expected
        end
    end
    @test collect(plan) == paths
end

@testset "Chapter 204 — image and video prompts share encoded answers" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    media = ((type="image", image=f.first_image), (type="video", video=f.frames, fps=2.0))
    chats = [[(role="user", content=Any[item, (type="text", text="Describe.")])] for item in media]
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor)
    ids(s) = encode(f.tokenizer, s; add_special_tokens=false)
    labels = Any["A你", "AB", "A", ids("AB"), "XY"]
    prompts = [prepare_hf_qwen3_vl_scoring(args..., chat; options..., cache, max_candidate_tokens=4)
               for (chat, cache) in zip(chats, (:dynamic, :static))]
    @test f.tower.calls[] == 2
    plan = prepare_hf_candidates(first(prompts), labels)
    for ranking in (:sum, :mean)
        joint = decide_hf_continuation(prompts, plan; ranking)
        @test joint == decide_hf_continuation(prompts, labels; ranking)
        full = score_hf_continuations(prompts, labels; ranking)
        @test full == [score_hf_continuations(p, plan; ranking) for p in prompts]
        @test continuation_consensus(full).winners == joint.winners
        top = top_hf_continuations(prompts, plan; ranking, k=2, distinct=true)
        @test [r.indices for r in top] == [r.indices for r in joint.reports]
        @test [r.results for r in top] == [r.results for r in joint.reports]
        for (prompt, report) in zip(prompts, joint.reports)
            @test report == decide_hf_continuation(prompt, labels; ranking)
            unique_top = top_hf_continuations(prompt, plan; k=4, ranking, distinct=true)
            @test unique_top == top_hf_continuations(prompt, labels; k=4, ranking, distinct=true)
            @test sort(unique_top.indices) == [1, 2, 3, 5]
            @test unique_top.indices[1:2] == report.indices
            @test unique_top.results[1:2] == report.results
            empty!(report.results[1].token_ids)
            empty!(report.prompt_ids)
            @test score_hf_continuations(prompt, plan; ranking) ==
                  score_hf_continuations(prompt, labels; ranking)
        end
    end
    @test f.tower.calls[] == 2
    @test score_hf_qwen3_vl(args..., chats[2], plan; options..., cache=:static) ==
          score_hf_continuations(prompts[2], labels)
    calls = f.tower.calls[]
    # "A" is a proper prefix of "AB". It remains a valid scoring answer
    # after a rejected generation, which must not trigger another vision pass.
    @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; options...,
        allowed_token_sequences=plan, max_new_tokens=4)
    @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats; options...,
        sampling_by_request=[nothing, (; allowed_token_sequences=plan)], max_new_tokens=4)
    @test f.tower.calls[] == calls
    @test decide_hf_continuation(prompts, plan) == decide_hf_continuation(prompts, labels)

    left = prepare_hf_candidates(prompts[1], ["A你", "A你"])
    right = prepare_hf_candidates(prompts[2], ["XY"])
    batch = generate_hf_qwen3_vl_batch(args..., chats; options..., cache=:static,
        max_new_tokens=4, stop_token_ids=Int[], allowed_token_sequences=left,
        sampling_by_request=[nothing, (; allowed_token_sequences=right)])
    @test [r.generated_ids for r in batch.results] == [ids("A你"), ids("XY")]
    @test all(r -> r.stop_reason === :sequence, batch.results)
    single = generate_hf_qwen3_vl(args..., chats[1]; options..., max_new_tokens=4,
        stop_token_ids=Int[], allowed_token_sequences=left)
    @test single.completion == "A你"
    # Building the generation trie collapses duplicates only for generation.
    @test score_hf_continuations(prompts[1], left) ==
          score_hf_continuations(prompts[1], ["A你", "A你"])
end

@testset "Chapter 204 — independent cursors for columns sharing a candidate set" begin
    model = _ch45_tiny_text_parameters()
    p = merge(model, (; final_norm=zero.(model.final_norm)))
    requests = [_ch159_text(n) for n in (2, 3, 1)]
    paths = [[3, 5], [3, 7, 9], [18, 21, 22, 24], [3, 5]]
    plan = prepare_hf_candidates(paths; vocab_size=64)
    draws = fill(0.1, 4, 3)
    draws[2, 2] = draws[1, 3] = 0.9
    batch(sequences; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests;
        strategy=:sample, sample_uniforms=draws, capture_distribution=true,
        max_new_tokens=4, allowed_token_sequences=sequences, stop_token_ids=[24], kw...)
    raw = batch(paths)
    @test [r.generated_ids for r in raw.results] == paths[1:3]
    @test [r.stop_reason for r in raw.results] == [:sequence, :sequence, :eos]
    out = batch(plan; cache=:static)
    @test out.results == raw.results
    req = requests[2]
    replay = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
        strategy=:sample, sample_uniforms=draws[:, 2], capture_distribution=true,
        max_new_tokens=4, allowed_token_sequences=plan, stop_token_ids=[24])
    @test replay.generated_ids == paths[2]
    @test replay.trace == raw.results[2].trace
    empty!(out.results[1].trace[1].distribution.token_ids)
    @test batch(plan).results == raw.results
    before = _ch159_snapshot(out.cache)
    @test_throws ArgumentError batch(plan; cache=out.cache, max_new_tokens=[4, 3, 4])
    @test_throws ArgumentError batch(plan; cache=out.cache, stop_token_ids=[7])
    @test isequal(_ch159_snapshot(out.cache), before)
    @test batch(plan; cache=out.cache).results == raw.results
end
