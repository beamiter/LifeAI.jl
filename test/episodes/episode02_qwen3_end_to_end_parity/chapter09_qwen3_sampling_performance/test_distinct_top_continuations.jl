using Test, Lux
using Random: Xoshiro
import LifeAI
using LifeAI: prepare_hf_candidates, prepare_hf_scoring, score_hf_continuations,
    top_hf_continuations, decide_hf_continuation

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Distinct top-k keeps first indices and stable ties" begin
    calls = Ref(0)
    logits = zeros(Float64, 3, 1, 1)
    function advance(id, depth)
        calls[] += 1
        return logits, depth + 1
    end
    prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, 3, 2, logits, 0)
    paths = [[3, 1], [3, 1], [2], [2], [3], [1], [3, 2]]
    plan = prepare_hf_candidates(prompt, paths)
    for answers in (paths, plan)
        start = calls[]
        for distinct in (0, 1, 1.0, nothing, :yes)
            @test_throws ArgumentError top_hf_continuations(prompt, answers; distinct)
        end
        for k in (false, true, 0, 6, big(typemax(Int)) + 1)
            @test_throws ArgumentError top_hf_continuations(prompt, answers; distinct=true, k)
        end
        @test calls[] == start
        @test top_hf_continuations(prompt, answers; k=3, distinct=false).indices == [3, 4, 5]
        for (ranking, expected) in ((:sum, [3, 5, 6, 1, 7]), (:mean, [1, 3, 5, 6, 7]))
            top = top_hf_continuations(prompt, answers; distinct=true, k=Int32(5), ranking)
            @test top.indices == expected
            @test top.decode_steps == 1
            @test top.results == score_hf_continuations(prompt, paths; ranking).results[expected]
            empty!(top.indices)
            empty!(top.results[1].token_ids)
            empty!(top.results[1].token_logprobs)
            @test collect(plan) == paths
            @test top_hf_continuations(prompt, answers; distinct=true, k=3, ranking).indices ==
                expected[1:3]
        end
    end

    duplicates = ([2], (2,), UInt8[2])
    for answers in (duplicates, prepare_hf_candidates(prompt, duplicates))
        only_one = top_hf_continuations(prompt, answers; distinct=true)
        @test only_one.indices == [1]
        @test only_one.decode_steps == 0
        @test_throws ArgumentError top_hf_continuations(prompt, answers; distinct=true, k=2)
        @test_throws ArgumentError decide_hf_continuation(prompt, answers)
    end
end

@testset "Single-token winners keep first indices across buffer replacements" begin
    n = 128
    logits = reshape(collect(1.0:n), :, 1, 1)
    prompt = LifeAI._hf_scoring_prompt((_, _) -> error("unexpected decode"),
                                      [1], nothing, n, 1, logits, nothing)
    paths = [[i] for i in 1:n for _ in 1:2]
    plan = prepare_hf_candidates(prompt, paths)
    for answers in (paths, plan), k in (2, 16, 17, 33)
        best = top_hf_continuations(prompt, answers; k, distinct=true)
        @test best.indices == [2i - 1 for i in n:-1:(n - k + 1)]
        @test [only(row.token_ids) for row in best.results] == collect(n:-1:(n - k + 1))
        @test best.decode_steps == 0
    end
end

@testset "Distinct Qwen3 choices collapse text and matching IDs before search" begin
    mktempdir() do dir
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 16, 4, 1; max_seq_len=16,
            num_kv_heads=2, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(205), model)
        bundle = (; model, parameters, states, tokenizer)
        ids = LifeAI.encode(tokenizer, "ab"; add_special_tokens=false)
        labels = Any["ab", ids, "a", "abc", "xyz", "a"]
        plan = prepare_hf_candidates(bundle, labels)
        no_device = _ -> error("unexpected device transfer")
        for answers in (labels, plan)
            @test_throws ArgumentError top_hf_continuations(bundle, "hi", answers;
                distinct=true, k=5, device=no_device)
            @test_throws ArgumentError top_hf_continuations(bundle, "hi", answers;
                distinct=1, device=no_device)
        end
        for cache in (:dynamic, :static)
            prompt = prepare_hf_scoring(bundle, "hi"; cache, max_candidate_tokens=plan.longest)
            for ranking in (:sum, :mean)
                full = score_hf_continuations(prompt, labels; ranking)
                field = ranking === :sum ? :logprob : :mean_logprob
                order = sort([1, 3, 4, 5]; by=i -> getproperty(full.results[i], field), rev=true)
                decision = decide_hf_continuation(prompt, plan; ranking)
                for answers in (labels, plan)
                    top = top_hf_continuations(prompt, answers; distinct=true, k=2, ranking)
                    @test top.indices == decision.indices == order[1:2]
                    @test top.results == decision.results == full.results[order[1:2]]
                    @test top.decode_steps == decision.decode_steps <= full.decode_steps
                    @test top_hf_continuations(bundle, "hi", answers;
                        distinct=true, k=2, ranking, cache) == top
                end
            end
        end
    end
end
