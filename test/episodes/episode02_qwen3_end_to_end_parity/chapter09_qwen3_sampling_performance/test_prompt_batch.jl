using Test, Lux
using Random: Xoshiro
import LifeAI
using LifeAI: prepare_hf_candidates, prepare_hf_scoring, score_hf_continuations,
    top_hf_continuations, decide_hf_continuation, continuation_consensus

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

mutable struct _Ch206Tokenizer
    calls::Int
    prefix::Int
end

function LifeAI.encode(t::_Ch206Tokenizer, label::AbstractString; add_special_tokens=false)
    t.calls += 1
    return [t.prefix, label == "A" ? 1 : 2]
end

@testset "Validate a whole group before decoding and reuse each tokenizer" begin
    calls = Ref(0)
    function make_prompt(t, width; limit=2)
        logits = zeros(Float32, width, 1, 1)
        function advance(id, parent)
            calls[] += 1
            return logits, parent + 1
        end
        return LifeAI._hf_scoring_prompt(advance, [1], t, width, limit, logits, 1)
    end
    a, b = _Ch206Tokenizer(0, 1), _Ch206Tokenizer(0, 1)
    p, q, r = make_prompt(a, 5), make_prompt(b, 4), make_prompt(a, 3)
    group = (p, q, r, p, q)
    labels = Any["A", "B", [1, 1], "A"]
    paths = [[1, 1], [1, 2], [1, 1], [1, 1]]
    plan = prepare_hf_candidates(paths; vocab_size=5)
    mismatch = make_prompt(_Ch206Tokenizer(0, 2), 5)
    missing_tokenizer = make_prompt(nothing, 4)
    short = make_prompt(a, 5; limit=1)
    narrow = make_prompt(a, 1)
    for f in (score_hf_continuations, top_hf_continuations, decide_hf_continuation)
        for invalid in ((), [], 1:typemax(Int), (p, q, 1), (p, q, short), [p, q, narrow])
            @test_throws ArgumentError f(invalid, labels)
            @test_throws ArgumentError f(invalid, plan)
        end
        @test_throws ArgumentError f((p, q, mismatch), labels)
        @test_throws ArgumentError f((p, q, missing_tokenizer), labels)
        @test_throws ArgumentError f(group, labels; ranking=:unknown)
    end
    for candidates in (labels, plan)
        @test_throws ArgumentError top_hf_continuations(group, candidates; k=3, distinct=true)
        @test_throws ArgumentError top_hf_continuations(group, candidates; k=false)
        @test_throws ArgumentError top_hf_continuations(group, candidates; distinct=1)
    end
    @test calls[] == 0

    for f in (score_hf_continuations, top_hf_continuations, decide_hf_continuation)
        a.calls = b.calls = 0
        actual = f(group, labels)
        @test a.calls == b.calls == 3
        @test f(group, paths) == f(group, plan) == actual
        @test f((p, missing_tokenizer, mismatch), plan) ==
            f((p, missing_tokenizer, mismatch), paths)
        @test a.calls == b.calls == 3
    end
    @test all(report -> report.decode_steps == 1, score_hf_continuations(group, labels))
    @test labels[3] == [1, 1] && collect(plan) == paths
end

@testset "Grouped Qwen3 scoring matches individual dynamic and static prompts" begin
    mktempdir() do dir
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 16, 4, 1; max_seq_len=16,
            num_kv_heads=2, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(206), model)
        bundle = (; model, parameters, states, tokenizer)
        labels = ["ab", "a", "abc", "ab", "xyz"]
        plan = prepare_hf_candidates(bundle, labels)
        p = prepare_hf_scoring(bundle, "hi!"; cache=:dynamic, max_candidate_tokens=plan.longest)
        q = prepare_hf_scoring(bundle, "a"; cache=:static, max_candidate_tokens=plan.longest)
        for ranking in (:sum, :mean), candidates in (labels, plan)
            group = (p, q, p)
            full = score_hf_continuations(group, candidates; ranking)
            @test full isa Vector
            @test full == [score_hf_continuations(prompt, labels; ranking) for prompt in group]
            @test score_hf_continuations([p], candidates; ranking) == full[1:1]
            consensus = continuation_consensus(full)
            decision = decide_hf_continuation(group, candidates; ranking)
            @test consensus.winners == decision.winners
            @test consensus.margins == decision.margins
            for distinct in (false, true)
                top = top_hf_continuations(collect(group), candidates; k=2, ranking, distinct)
                @test top isa Vector
                @test top == [top_hf_continuations(prompt, labels; k=2, ranking, distinct)
                              for prompt in group]
                if distinct
                    @test all(t.indices == d.indices && t.results == d.results
                              for (t, d) in zip(top, decision.reports))
                end
                empty!(top[1].indices)
                empty!(top[1].results[1].token_ids)
                @test top[3] == top_hf_continuations(p, labels; k=2, ranking, distinct)
            end
            empty!(full[1].prompt_ids)
            empty!(full[1].results[1].token_ids)
            empty!(full[1].results[1].token_logprobs)
            @test full[3] == score_hf_continuations(p, labels; ranking)
        end
    end
end
