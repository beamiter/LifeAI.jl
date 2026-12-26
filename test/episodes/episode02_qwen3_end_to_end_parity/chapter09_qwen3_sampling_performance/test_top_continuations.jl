using Test
using Random: Xoshiro
using Lux
import LifeAI
using LifeAI: GPTModel, load_hf_qwen3_tokenizer, prepare_hf_scoring,
    score_hf_continuations, top_hf_continuations, vocab_size

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Exact top candidates on a reusable Qwen3 prompt" begin
    mktempdir() do dir
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = GPTModel(vocab_size(tokenizer), 16, 4, 2; max_seq_len=12,
            num_kv_heads=2, use_qk_norm=true, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(202), model)
        bundle = (; model, tokenizer, parameters, states)
        labels = ["a", "b", "ab", "a", "xyza", " i", "xyz", "你好", "ab", "b!"]
        paths = [LifeAI.encode(tokenizer, s; add_special_tokens=false) for s in labels]
        no_transfer = _ -> error("invalid request reached the device")
        for cache in (:dynamic, :static)
            @test_throws ArgumentError top_hf_continuations(bundle, "hi!", labels;
                cache, k=length(labels)+1, device=no_transfer)
            @test_throws ArgumentError top_hf_continuations(bundle, "hi!", [[1], [0]];
                cache, device=no_transfer)
            @test_throws ArgumentError top_hf_continuations(bundle, fill(1, 12), [[1], [2, 3]];
                cache, device=no_transfer)
            prompt = prepare_hf_scoring(bundle, "hi!"; cache, max_candidate_tokens=6)
            for ranking in (:sum, :mean)
                reference = score_hf_continuations(bundle, "hi!", labels; cache, ranking)
                field = ranking === :sum ? :logprob : :mean_logprob
                order = sortperm([getproperty(row, field) for row in reference.results]; rev=true)
                for k in (1, 2, 6, length(labels))
                    actual = top_hf_continuations(prompt, labels; k=Int32(k), ranking)
                    @test actual.indices == order[1:k]
                    @test first(actual.indices) == reference.best_index
                    @test actual.results == reference.results[order[1:k]]
                    @test actual.prompt_ids == reference.prompt_ids
                    @test actual.ranking === ranking
                    @test 0 <= actual.decode_steps <= reference.decode_steps
                    @test top_hf_continuations(prompt, paths; k, ranking) == actual
                end
                @test top_hf_continuations(bundle, "hi!", labels; cache, ranking, k=2) ==
                    top_hf_continuations(prompt, paths; ranking, k=2)
                @test score_hf_continuations(prompt, labels; ranking) == reference
            end
        end
    end
end

@testset "Pruning, validation and independent results" begin
    calls, fail = Ref(0), Ref(false)
    logits = reshape(log.([0.7, 0.3]), 2, 1, 1)
    function advance(id, depth)
        calls[] += 1
        yield()
        fail[] && error("interrupted decode")
        logits[:, 1, 1] .= [0.0, -1000.0]
        return logits, depth + 1
    end
    prompt = LifeAI._hf_scoring_prompt(advance, [2], nothing, 2, 4, logits, 1)
    paths = [[2, 1, 1, 1], [1], [2], [2, 1, 1, 1]]
    for k in (false, true, 0, -1, 1.5, big(2)^80, 5, nothing)
        @test_throws ArgumentError top_hf_continuations(prompt, paths; k)
    end
    for invalid in ([], [[1], []], [[1], [2, 0]], [[1], [2, 3]], [[1], fill(2, 5)])
        @test_throws ArgumentError top_hf_continuations(prompt, invalid)
    end
    @test_throws ArgumentError top_hf_continuations(prompt, ["i"])
    @test_throws ArgumentError top_hf_continuations(prompt, paths; ranking=:other)
    top = top_hf_continuations(prompt, paths)
    @test top.indices == [2]
    ranked = top_hf_continuations(prompt, [[2], [1], [2]]; k=2)
    @test ranked.indices == [2, 1]
    @test_throws ArgumentError LifeAI.continuation_consensus([ranked])
    full = score_hf_continuations(prompt, [[1], [2]])
    @test_throws ArgumentError LifeAI.continuation_consensus([full, ranked])
    @test top.decode_steps == calls[] == 0
    fail[] = true
    @test_throws ErrorException top_hf_continuations(prompt, paths; ranking=:mean)
    fail[] = false
    best = top_hf_continuations(prompt, paths; ranking=:mean, k=2)
    @test best.indices == [1, 4]
    @test best.decode_steps == 3
    @test best.results[1] == best.results[2]
    @test best.results[1].token_ids !== best.results[2].token_ids
    @test best.results[1].token_logprobs !== best.results[2].token_logprobs
    jobs = [Threads.@spawn top_hf_continuations(prompt, paths; ranking=:mean, k=2) for _ in 1:8]
    @test all(==(best), fetch.(jobs))
    @test calls[] == 1 + 9 * 3
    empty!(best.prompt_ids)
    empty!(best.results[1].token_ids)
    fill!(best.results[1].token_logprobs, NaN)
    @test top_hf_continuations(prompt, paths) == top
    @test length(paths[1]) == 4
    singles = [[isodd(i) ? 2 : 1] for i in 1:60]
    for k in (1, 16, 17, 29, 50, 60)
        actual = top_hf_continuations(prompt, singles; k)
        @test actual.indices == [2:2:60; 1:2:59][1:k]
        @test actual.decode_steps == 0
    end
end
