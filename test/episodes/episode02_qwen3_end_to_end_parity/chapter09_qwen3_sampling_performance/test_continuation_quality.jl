using Test, Lux
using Random: Xoshiro
import LifeAI
using LifeAI: evaluate_continuations, continuation_distribution, prepare_hf_candidates,
    prepare_hf_scoring, score_hf_continuations, top_hf_continuations, decide_hf_continuation

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Coverage, accuracy and losses with duplicate or absent answers" begin
    row(ids, p) = (; token_ids=ids, logprob=log(p), mean_logprob=log(p) / length(ids))
    # At temperature 1 the distinct answers have weights [1, 2, 2]/5
    # and [2, 1]/3. The latter ranking reverses under total log probability.
    a = (; ranking=:sum, results=[row([1, 2], 1/16), row([1, 2], 1/16),
                                 row([1], 1/8), row([1], 1/8), row([3], 1/8)])
    b = (; ranking=:mean, results=[row([8, 9], 1/16), row([7], 1/8)])
    reports = Any[a, b, a]
    targets = (UInt8(4), Int128(2), nothing)
    snapshot = deepcopy(reports)
    quality = evaluate_continuations(reports, targets)
    @test quality == evaluate_continuations((a, b, a), Any[4, 2, nothing])
    @test quality.count === 3 && quality.covered === 2 && quality.correct === 1
    @test quality.coverage ≈ 2/3
    @test quality.accuracy ≈ 1/3
    @test quality.covered_accuracy ≈ 1/2
    @test quality.mean_nll ≈ (log(5/2) + log(3)) / 2
    @test quality.mean_brier ≈ (14/25 + 8/9) / 2
    @test quality.temperature === 1.0
    @test quality.results isa Vector && length(quality.results) == 3

    hit, miss, absent = quality.results
    @test hit.best_index === hit.target_index === 3 && hit.correct === true
    @test hit.probability ≈ 2/5
    @test hit.nll ≈ log(5/2)
    @test hit.brier ≈ 14/25
    @test miss.best_index === 1 && miss.target_index === 2 && miss.correct === false
    @test miss.probability ≈ 1/3
    @test miss.nll ≈ log(3)
    @test miss.brier ≈ 8/9
    @test absent.best_index === 3 && absent.correct === false
    @test absent.target_index === absent.probability === absent.nll === absent.brier === nothing

    # The later tied winner has equal probability but is a different answer.
    tied = only(evaluate_continuations(a, 5).results)
    @test tied.best_index == 3 && tied.target_index == 5 && !tied.correct
    @test tied.probability ≈ hit.probability
    @test evaluate_continuations(a, big(4)) == evaluate_continuations((a,), [3])
    cold = evaluate_continuations(a, 2; temperature=1//2)
    @test cold.temperature === 0.5
    @test only(cold.results).target_index == 1
    @test only(cold.results).probability ≈ 1/9
    @test cold.mean_nll ≈ log(9)
    @test cold.mean_brier ≈ 32/27
    @test reports == snapshot
end

@testset "No coverage and one distinct answer" begin
    report = (; ranking=:sum, results=[(; token_ids=[7], logprob=-4) for _ in 1:3])
    alone = evaluate_continuations(report, 3)
    @test alone.count == alone.covered == alone.correct == 1
    @test alone.coverage == alone.accuracy == alone.covered_accuracy == 1
    @test iszero(alone.mean_nll) && iszero(alone.mean_brier)
    @test only(alone.results).probability == 1 && only(alone.results).target_index == 1
    @test evaluate_continuations(report, nothing) == evaluate_continuations([report], (nothing,))
    absent = evaluate_continuations((report, report), [nothing, nothing])
    @test absent.count == 2 && absent.covered == absent.correct == 0
    @test iszero(absent.coverage) && iszero(absent.accuracy)
    @test absent.covered_accuracy === absent.mean_nll === absent.mean_brier === nothing
    @test all(r -> !r.correct && r.best_index == 1 && isnothing(r.target_index), absent.results)
end

@testset "Pair reports and targets by position across different vector axes" begin
    rows = [(; token_ids=[id], logprob=-Float64(id)) for id in (9, 2, 1, 1)]
    # The third candidate duplicates the second, although the view's axes are 2:4.
    report = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:4)))
    reports = view(fill(report, 3), Base.IdentityUnitRange(2:3))
    targets = view([9, 9, 3, 1], Base.IdentityUnitRange(3:4))
    expected = evaluate_continuations(fill((; ranking=:sum, results=rows[2:4]), 2), [2, 1])
    @test evaluate_continuations(reports, [3, 1]) == expected
    @test evaluate_continuations([report, report], targets) == expected
    @test evaluate_continuations(reports, targets) == expected
end

@testset "Reject invalid labels and validate even uncovered reports" begin
    row = (; token_ids=[3], logprob=-1.0)
    report = (; ranking=:sum, results=[row])
    for target in (true, false, 0, -1, 2, big(typemax(Int)) + 1, 1.0, 1//1, "1", missing)
        @test_throws ArgumentError evaluate_continuations(report, target)
        @test_throws ArgumentError evaluate_continuations([report, report], (1, target))
    end
    for (reports, targets) in (([], []), ((), ()), ((report,), ()), ([report], [1, 1]),
                               ((report, report), [1]), ([report], 1), ((report,), nothing),
                               (report, [1]), (report, (nothing,)), (([report],), (1,)))
        @test_throws ArgumentError evaluate_continuations(reports, targets)
    end
    for bad in (nothing, (; ranking=:other, results=[row]), merge(report, (; indices=[1])),
                (; ranking=:sum, results=[row, merge(row, (; logprob=NaN))]),
                (; ranking=:sum, results=[row, merge(row, (; logprob=-2.0))]))
        @test_throws ArgumentError evaluate_continuations((report, bad), (1, nothing))
    end
    for temperature in (true, 0, -1, NaN, Inf, nothing, big(2)^2048, BigFloat(2)^(-2048))
        @test_throws ArgumentError evaluate_continuations(report, 1; temperature)
        @test_throws ArgumentError evaluate_continuations([report], [nothing]; temperature)
    end
end

@testset "Qwen3 label evaluation across dynamic and static prompts" begin
    mktempdir() do dir
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 16, 4, 1; max_seq_len=16,
            num_kv_heads=2, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(208), model)
        bundle = (; model, parameters, states, tokenizer)
        ids = LifeAI.encode(tokenizer, "ab"; add_special_tokens=false)
        labels = Any["ab", ids, "a", "abc", "xyz"]
        plan = prepare_hf_candidates(bundle, labels)
        p = prepare_hf_scoring(bundle, "hi!"; cache=:dynamic, max_candidate_tokens=plan.longest)
        q = prepare_hf_scoring(bundle, "a"; cache=:static, max_candidate_tokens=plan.longest)
        for ranking in (:sum, :mean)
            reports = score_hf_continuations((p, q), plan; ranking)
            quality = evaluate_continuations(reports, [2, 5]; temperature=1.5)
            @test quality.coverage == 1 && quality.accuracy == quality.covered_accuracy
            @test quality == evaluate_continuations(
                score_hf_continuations((p, q), labels; ranking), (1, 5); temperature=1.5)
            for (report, result, target) in zip(reports, quality.results, (1, 5))
                dist = continuation_distribution(report; temperature=1.5)
                slot = findfirst(==(target), dist.indices)
                @test result.best_index == report.best_index
                @test result.target_index == target
                @test result.correct === (report.best_index == target)
                @test result.probability ≈ dist.probabilities[slot]
                @test result.nll ≈ -dist.logprobs[slot]
                @test result.brier ≈ sum(abs2, dist.probabilities .- (dist.indices .== target))
            end
        end
        @test_throws ArgumentError evaluate_continuations(top_hf_continuations(p, plan), 1)
        @test_throws ArgumentError evaluate_continuations(
            top_hf_continuations((p, q), plan; k=length(plan)), [1, 2])
        @test_throws ArgumentError evaluate_continuations(decide_hf_continuation(q, plan), nothing)
    end
end

@testset "Summary-only evaluation preserves both loss reductions and validates every report" begin
    function question(a, b)
        return (; ranking=:sum, results=[(; token_ids=[i], logprob=i == 1 ? a : b)
                                         for i in (1, 2, 1)])
    end
    rare = question(0.0, -372.7)
    huge = question(floatmax(Float64), -floatmax(Float64))
    tied = question(-2.0, -2.0)
    reports = view([question(-1.0, -log(i)) for i in 1:2050], Base.IdentityUnitRange(2:2050))
    labels = Union{Int,Nothing}[i % 7 == 0 ? nothing : mod1(i, 3) for i in 1:2051]
    targets = view(labels, Base.IdentityUnitRange(3:2051))
    for (rs, ys) in ((reports, targets), (rare, 3), (huge, 2), (tied, nothing),
                     ((huge, tied, rare), (1, 2, nothing)), ((rare, tied), (nothing, nothing)))
        for temperature in (1.0, 2.0, 0.25)
            full = evaluate_continuations(rs, ys; temperature)
            @test full == evaluate_continuations(rs, ys; temperature, summary_only=false)
            @test isequal(evaluate_continuations(rs, ys; temperature, summary_only=true),
                          merge(full, (; results=nothing)))
        end
    end
    bad = deepcopy(tied)
    bad.results[3] = merge(bad.results[3], (; logprob=0.0))
    @test_throws ArgumentError evaluate_continuations((rare, bad), (3, nothing); summary_only=true)
    @test_throws ArgumentError evaluate_continuations(rare, 4; summary_only=true)
    @test_throws ArgumentError evaluate_continuations(rare, nothing; temperature=0, summary_only=true)
end
