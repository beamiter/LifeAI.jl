using Test, Lux
using Random: Xoshiro
import LifeAI
using LifeAI: HFCandidateSet, prepare_hf_candidates, prepare_hf_scoring, score_hf_continuations,
    top_hf_continuations, decide_hf_continuation

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

mutable struct _Ch204Tokenizer
    calls::Int
    first_id::Int
end

function LifeAI.encode(tokenizer::_Ch204Tokenizer, label::AbstractString; add_special_tokens=false)
    tokenizer.calls += 1
    return [tokenizer.first_id, label == "A" ? 2 : 3]
end

@testset "Candidate set validation and stable ownership" begin
    for width in (false, 0, -1, 3.0, big(typemax(Int)) + 1)
        @test_throws ArgumentError prepare_hf_candidates([[1]]; vocab_size=width)
    end
    for bad in (nothing, (), [], ["hi"], [Int[]], [[true]], [[0]], [[4]], [[1.0]],
                [1:1_000_001], [[1], fill(1, 1_000_000)])
        @test_throws ArgumentError prepare_hf_candidates(bad; vocab_size=3)
    end
    a = UInt8[3, 1]
    plan = prepare_hf_candidates((a, (1, 2), [3, 1], [2]); vocab_size=Int128(4))
    @test plan isa HFCandidateSet
    @test length(plan) == 4
    @test plan.longest == 2
    @test occursin("distinct=3", sprint(show, plan))
    empty!(a)
    empty!(plan[begin])
    @test plan[1] == plan[3] == [3, 1]
    @test plan[end] == [2]
    @test_throws BoundsError plan[0]
    @test_throws BoundsError plan[5]
    ids = collect(plan)
    @test ids == [[3, 1], [1, 2], [3, 1], [2]]
    empty!(ids[3])
    @test plan[3] == [3, 1]
end

@testset "Fixed IDs across prompts, padding widths and concurrency" begin
    tokenizer = _Ch204Tokenizer(0, 1)
    calls = Threads.Atomic{Int}(0)
    function prompt(width, limit; tok=nothing)
        logits = zeros(Float64, width, 1, 1)
        function advance(id, parent)
            Threads.atomic_add!(calls, 1)
            logits[:, 1, 1] .= 0
            logits[id, 1, 1] = parent
            yield()
            return logits, parent + 1
        end
        return LifeAI._hf_scoring_prompt(advance, [1], tok, width, limit, logits, 1)
    end
    p = prompt(4, 2; tok=tokenizer)
    labels = Any["B", [1, 2], "A", "B", [3, 2]]
    plan = prepare_hf_candidates(p, labels)
    paths = collect(plan)
    @test paths == [[1, 3], [1, 2], [1, 2], [1, 3], [3, 2]]
    @test tokenizer.calls == 3
    tokenizer.first_id = 2
    empty!(labels[2])
    empty!(labels)
    q = prompt(3, 2)
    r = prompt(5, 3)
    narrow = prompt(2, 2)
    short = prompt(5, 1)
    @test_throws ArgumentError prepare_hf_candidates(short, paths)
    @test_throws ArgumentError score_hf_continuations(p, plan; ranking=:other)
    @test_throws ArgumentError top_hf_continuations(p, plan; k=6)
    @test_throws ArgumentError decide_hf_continuation(p, prepare_hf_candidates(p, [[1], [1]]))
    for invalid in (narrow, short)
        @test_throws ArgumentError score_hf_continuations(invalid, plan)
        @test_throws ArgumentError top_hf_continuations(invalid, plan)
        @test_throws ArgumentError decide_hf_continuation((p, q, invalid), plan)
    end
    @test calls[] == 0
    for ranking in (:sum, :mean)
        group = (p, q, r)
        expected = decide_hf_continuation(group, paths; ranking)
        actual = decide_hf_continuation(group, plan; ranking)
        @test actual == expected
        @test actual.reports[1].results[1].token_ids !== actual.reports[2].results[1].token_ids
        for row in actual.reports
            empty!(row.results[1].token_ids)
            empty!(row.results[1].token_logprobs)
            empty!(row.indices)
        end
        @test decide_hf_continuation(group, plan; ranking) == expected
        tasks = [Threads.@spawn decide_hf_continuation(group, plan; ranking) for _ in 1:8]
        @test all(==(expected), fetch.(tasks))
        @test collect(plan) == paths
    end
    @test tokenizer.calls == 3
end

@testset "Qwen3 candidates across one-shot calls and saved prompts" begin
    mktempdir() do dir
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 16, 4, 1; max_seq_len=16,
            num_kv_heads=2, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(204), model)
        bundle = (; model, parameters, states, tokenizer)
        for labels in (["c", "b", "b", "a"], ["xy", "a", "abc", "ab", "abc", "你好"])
            plan = prepare_hf_candidates(bundle, labels)
            @test plan.longest == maximum(length, collect(plan))
            @test collect(prepare_hf_candidates(tokenizer, labels)) == collect(plan)
            for cache in (:dynamic, :static)
                prompt = prepare_hf_scoring(bundle, "hi!"; cache, max_candidate_tokens=plan.longest)
                for ranking in (:sum, :mean)
                    full = score_hf_continuations(prompt, labels; ranking)
                    top = top_hf_continuations(prompt, labels; k=length(plan), ranking)
                    choice = decide_hf_continuation(prompt, labels; ranking)
                    @test score_hf_continuations(bundle, "hi!", plan; cache, ranking) == full
                    @test top_hf_continuations(bundle, "hi!", plan; cache, ranking, k=length(plan)) == top
                    @test decide_hf_continuation(bundle, "hi!", plan; cache, ranking) == choice
                    for f in (s -> score_hf_continuations(prompt, s; ranking),
                              s -> top_hf_continuations(prompt, s; k=length(plan), ranking),
                              s -> decide_hf_continuation(prompt, s; ranking))
                        expected = f(labels)
                        actual = f(plan)
                        @test actual == expected
                        for row in actual.results
                            empty!(row.token_ids)
                            empty!(row.token_logprobs)
                        end
                        @test f(plan) == expected
                    end
                end
            end
        end
        oversize = prepare_hf_candidates([[model.vocab_size + 1]]; vocab_size=model.vocab_size + 1)
        no_device = _ -> error("unexpected device transfer")
        @test_throws ArgumentError score_hf_continuations(bundle, "hi", oversize; device=no_device)
        @test_throws ArgumentError top_hf_continuations(bundle, "hi", oversize; device=no_device)
    end
end
