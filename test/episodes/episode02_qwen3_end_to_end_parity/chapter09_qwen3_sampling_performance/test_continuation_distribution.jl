using Test, Lux
using Random: Xoshiro
import LifeAI
using LifeAI: continuation_distribution, prepare_hf_candidates, prepare_hf_scoring,
    score_hf_continuations, top_hf_continuations, decide_hf_continuation

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Continuation distributions keep the first occurrence of each path" begin
    row(ids, mass) = (; token_ids=ids, logprob=log(mass), mean_logprob=log(mass) / length(ids))
    rows = [row([1, 2], 1/16), row([1, 2], 1/16), row([1], 1/8), row([1], 1/8), row([3], 1/8)]
    report = (; ranking=:sum, results=rows)
    # The winner ties with the last row. Its input index is 3, even
    # though it occupies the second slot after duplicates are removed.
    dist = continuation_distribution(report)
    @test dist.indices isa Vector{Int} && dist.indices == [1, 3, 5]
    @test dist.probabilities isa Vector{Float64} && dist.probabilities ≈ [1, 2, 2] ./ 5
    @test dist.logprobs isa Vector{Float64} && dist.logprobs ≈ log.([1, 2, 2] ./ 5)
    @test dist.entropy isa Float64
    @test dist.entropy ≈ log(5) - 4/5 * log(2)
    @test dist.best_index === 3
    @test dist.ranking === :sum && dist.temperature === 1.0

    cold = continuation_distribution(report; temperature=1//2)
    @test cold.temperature === 0.5
    @test cold.best_index === dist.best_index
    @test cold.probabilities ≈ [1, 4, 4] ./ 9
    # The two-token label gains weight under per-token geometric means.
    averaged = continuation_distribution((; ranking=:mean, results=view(rows, :)))
    @test averaged.ranking === :mean && averaged.best_index === 1
    @test averaged.indices == dist.indices
    @test averaged.probabilities ≈ [2, 1, 1] ./ 4
end

@testset "Retain finite log weights even with low ambient BigFloat precision" begin
    huge = floatmax(Float64)
    rows = [(; token_ids=[1], logprob=-huge/2), (; token_ids=[2], logprob=huge)]
    setprecision(BigFloat, 24) do
        d = continuation_distribution((; ranking=:sum, results=rows); temperature=1.5)
        @test d.logprobs == [-huge, 0.0]
        @test d.probabilities == [0.0, 1.0] && iszero(d.entropy)
        @test precision(BigFloat) == 24
    end
end

@testset "Independent distributions for heterogeneous reports" begin
    a = (; ranking=:sum, results=[(; token_ids=[3], logprob=-2), (; token_ids=[1], logprob=-1)])
    b = (; ranking=:mean, results=[(; token_ids=[5, 6], mean_logprob=-1//3) for _ in 1:3])
    only_path = continuation_distribution(b)
    @test only_path.indices == [1] && only_path.best_index === 1
    @test only_path.probabilities == [1.0] && only_path.logprobs == [0.0]
    @test iszero(only_path.entropy)
    @test continuation_distribution((a,)) == [continuation_distribution(a)]
    shifted = view([b, a, b], Base.IdentityUnitRange(2:3))
    @test continuation_distribution(shifted) == continuation_distribution([a, b])
    for group in ((a, b, a), Any[a, b, a])
        snapshot = deepcopy(group)
        batch = continuation_distribution(group; temperature=2f0)
        @test batch isa Vector
        @test batch == [continuation_distribution(r; temperature=2) for r in group]
        @test batch[1].probabilities ≈ [1, exp(0.5)] ./ (1 + exp(0.5))
        @test batch[2].temperature === 2.0
        empty!(batch[1].indices)
        empty!(batch[1].probabilities)
        empty!(batch[1].logprobs)
        @test batch[3] == continuation_distribution(a; temperature=2)
        @test group == snapshot
    end
end

@testset "Reject malformed and incomplete scoring reports" begin
    row = (; token_ids=[1], logprob=-1.0, mean_logprob=-1.0)
    valid = (; ranking=:sum, results=[row])
    many = fill((; token_ids=fill(1, 1001), logprob=-1.0), 1000)
    @test_throws ArgumentError continuation_distribution((; ranking=:sum, results=many))
    for bad in (nothing, (), [], [nothing], (valid, nothing), ([valid],), 1:typemax(Int),
                (; ranking=:sum), (; ranking=:sum, results=1:typemax(Int)),
                (; results=[row]), (; ranking=:other, results=[row]),
                (; ranking=:sum, results=[]), (; ranking=:sum, results=(row,)),
                merge(valid, (; indices=[1])))
        @test_throws ArgumentError continuation_distribution(bad)
    end
    for temperature in (true, false, 0, -1, NaN, Inf, -Inf, "1", nothing,
                        big(2)^2048, BigFloat(2)^(-2048))
        @test_throws ArgumentError continuation_distribution(valid; temperature)
        @test_throws ArgumentError continuation_distribution([valid]; temperature)
    end
    for ranking in (:sum, :mean)
        invalid(last_row) = (; ranking, results=Any[row, last_row])
        for bad in (nothing, (; token_ids=[2]), (; logprob=-1, mean_logprob=-1))
            @test_throws ArgumentError continuation_distribution(invalid(bad))
        end
        for token_ids in (Int[], [1, 0], [-1], UInt8[1], [true], [1.0], (1,), nothing)
            @test_throws ArgumentError continuation_distribution(invalid(merge(row, (; token_ids))))
        end
        # Validate repeated paths too, including when an earlier report is valid.
        for score in (true, false, NaN, Inf, -Inf, big(2)^2048, "1", nothing, -2.0)
            repeated = ranking === :sum ? merge(row, (; logprob=score)) :
                                         merge(row, (; mean_logprob=score))
            @test_throws ArgumentError continuation_distribution((valid, invalid(repeated)))
        end
    end
end

@testset "Normalize complete Qwen3 reports across dynamic and static prompts" begin
    mktempdir() do dir
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 16, 4, 1; max_seq_len=16,
            num_kv_heads=2, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(207), model)
        bundle = (; model, parameters, states, tokenizer)
        ids = LifeAI.encode(tokenizer, "ab"; add_special_tokens=false)
        labels = Any["ab", ids, "a", "abc", "xyz"]
        plan = prepare_hf_candidates(bundle, labels)
        p = prepare_hf_scoring(bundle, "hi!"; cache=:dynamic, max_candidate_tokens=plan.longest)
        q = prepare_hf_scoring(bundle, "a"; cache=:static, max_candidate_tokens=plan.longest)
        for ranking in (:sum, :mean)
            full = score_hf_continuations((p, q), plan; ranking)
            batch = continuation_distribution(full; temperature=1.5)
            @test batch[1] == continuation_distribution(
                score_hf_continuations(bundle, "hi!", labels; ranking); temperature=1.5)
            for (dist, report) in zip(batch, full)
                @test dist.indices == [1, 3, 4, 5]
                @test dist.best_index == report.best_index
                field = ranking === :sum ? :logprob : :mean_logprob
                weights = [exp(getproperty(report.results[i], field) / 1.5) for i in dist.indices]
                expected = weights ./ sum(weights)
                @test dist.probabilities ≈ expected
                @test dist.logprobs ≈ log.(expected)
                @test dist.entropy ≈ -sum(expected .* log.(expected))
            end
        end
        @test_throws ArgumentError continuation_distribution(top_hf_continuations(p, plan))
        @test_throws ArgumentError continuation_distribution(
            top_hf_continuations((p, q), plan; k=length(plan)))
        @test_throws ArgumentError continuation_distribution(decide_hf_continuation(q, plan))
    end
end
