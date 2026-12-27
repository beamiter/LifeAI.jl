# Standalone CPU stress test. Run with julia --project=. and this file's path.
module Chapter205DistinctTop
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

# Reuse a single output buffer. A given prefix always selects the same
# column regardless of which siblings the search has skipped.
function synthetic_prompt(table, limit, trace)
    vocab, columns = size(table)
    buffer = reshape(copy(table[:, 1]), :, 1, 1)
    function advance(id, parent)
        push!(trace, (parent, id))
        child = mod1(11parent + id, columns)
        copyto!(buffer, 1, table, (child - 1) * vocab + 1, vocab)
        return buffer, child
    end
    return LifeAI._hf_scoring_prompt(advance, [1], nothing, vocab, limit, buffer, 1)
end

function check_paths(paths, table, ks)
    trace = Tuple{Int,Int}[]
    prompt = synthetic_prompt(table, maximum(length, paths), trace)
    plan = LifeAI.prepare_hf_candidates(prompt, paths)
    for ranking in (:sum, :mean)
        # Rank *all* rows first, then remove duplicates in rank order.
        # In particular, tied labels retain their original input indices.
        full = LifeAI.score_hf_continuations(prompt, paths; ranking)
        field = ranking === :sum ? :logprob : :mean_logprob
        order = sortperm([getproperty(row, field) for row in full.results]; rev=true)
        distinct_order = unique(i -> paths[i], order)
        for (options, expected) in ((NamedTuple(), order), ((; distinct=true), distinct_order))
            for k in unique([1; min.(ks, length(expected)); length(expected)])
                chosen = expected[1:k]
                empty!(trace)
                raw = LifeAI.top_hf_continuations(prompt, paths; k, ranking, options...)
                @test raw.indices == chosen
                @test isequal(raw.results, full.results[chosen])
                @test raw.prompt_ids == full.prompt_ids && raw.ranking === ranking
                @test raw.decode_steps == length(trace) <= full.decode_steps
                visits = copy(trace)
                empty!(trace)
                reused = LifeAI.top_hf_continuations(prompt, plan; k, ranking, options...)
                @test isequal(reused, raw)
                @test trace == visits
            end
        end
        empty!(trace)
        for candidates in (paths, plan)
            @test_throws ArgumentError LifeAI.top_hf_continuations(prompt, candidates;
                k=length(distinct_order) + 1, ranking, distinct=true)
        end
        @test isempty(trace)
    end
end

@testset "Distinct top-k vs exhaustive stable ranking" begin
    rng = Xoshiro(205)
    for trial in 1:96
        @testset "tree $trial" begin
            vocab = rand(rng, 2:17)
            paths = [[1], [1], [2]]
            for _ in 1:rand(rng, 3:40)
                prior = rand(rng, paths)
                prefix = prior[1:rand(rng, 0:length(prior))]
                path = [prefix; rand(rng, 1:vocab, rand(rng, 1:8))]
                push!(paths, path, copy(path), path[1:rand(rng, 1:length(path))])
            end
            shuffle!(rng, paths)
            table = if trial % 8 == 0
                zeros(vocab, 37)
            elseif trial % 3 == 0
                rand(rng, [-1000.0, -1.0, -0.0, 0.0, nextfloat(1.0), 1000.0], vocab, 37)
            else
                randn(rng, Float32, vocab, 37)
            end
            check_paths(paths, table, [2, rand(rng, 1:length(unique(paths)))])
        end
    end
end

@testset "Duplicate winners, tied prefixes and a single distinct answer" begin
    # The first 64 rows fill the default top-k. Distinct search must still
    # visit lower-scoring branches to find the next two answers.
    paths = [fill([1], 64); [[3, 2], [2, 3], [3, 2], [2, 3, 1]]]
    check_paths(paths, reshape([9.0, 0.0, 0.0], :, 1), [2, 3, 4])
    check_paths(fill([2, 1], 64), zeros(2, 1), [2, 32])
    prefix = fill(1, 4096)
    deep = [[prefix; 3], prefix, copy(prefix), [prefix; 1; 3], [prefix; 2], [prefix; 3]]
    check_paths(deep, zeros(3, 1), [2, 3])
end

@testset "Single-token cutoffs, replacements and rounded scores" begin
    rng = Xoshiro(1205)
    vocab = 1024
    paths = [[id] for id in 1:vocab for _ in 1:3]
    ks = [2, 8, 16, 17, 32, 64, 65, 257, 513, 1023]
    # Every later distinct label improves the cutoff.
    check_paths(paths, reshape(collect(1.0:vocab), :, 1), ks)
    shuffle!(rng, paths)
    check_paths(paths, zeros(vocab, 1), ks)
    check_paths(paths, randn(rng, Float32, vocab, 1), ks)
    # Different raw logits can map to the same log probability, even -Inf.
    # Selection must rank the reported scores and retain ties by input order.
    extreme = fill(-floatmax(Float64), vocab, 1)
    extreme[1] = floatmax(Float64)
    extreme[2:3:end] .= randn(rng, length(2:3:vocab))
    check_paths(paths, extreme, ks)
end
end
