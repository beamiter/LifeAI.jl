# Standalone CPU stress test. Run with julia --project=. and this file's path.
module Chapter204CandidateReuse
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

# The decoder overwrites its output buffer on every step. The next column
# depends only on the parent state and token, even when branches are pruned.
function synthetic_prompt(table, trace, limit)
    vocab, columns = size(table)
    buffer = reshape(copy(table[:, 1]), :, 1, 1)
    function advance(id, parent)
        push!(trace, (parent, id))
        child = mod1(7parent + id, columns)
        copyto!(buffer, 1, table, (child - 1) * vocab + 1, vocab)
        return buffer, child
    end
    return LifeAI._hf_scoring_prompt(advance, [1], nothing, vocab, limit, buffer, 1)
end

function compare_calls(f, trace, paths, plan)
    empty!(trace)
    expected = f(paths)
    visits = copy(trace)
    empty!(trace)
    actual = f(plan)
    @test isequal(actual, expected)
    @test length(trace) == actual.decode_steps && trace == visits
    return actual
end

function check_paths(rng, paths, table; wider=false)
    trace = Tuple{Int,Int}[]
    limit = maximum(length, paths)
    prompt = synthetic_prompt(table, trace, limit)
    partner = synthetic_prompt(vcat(table, table[1:1, :]), trace, limit)
    source = deepcopy(paths)
    # A set prepared for a padded vocabulary can also target a narrower one.
    plan = wider ? LifeAI.prepare_hf_candidates(source; vocab_size=size(table, 1) + 3) :
                   LifeAI.prepare_hf_candidates(prompt, source)
    foreach(empty!, source)
    empty!(plan[1])
    @test length(plan) == length(paths) && plan.longest == limit
    @test all(i -> plan[i] == paths[i], eachindex(paths))
    for ranking in (:sum, :mean)
        full = compare_calls(trace, paths, plan) do p
            LifeAI.score_hf_continuations(prompt, p; ranking)
        end
        field = ranking === :sum ? :logprob : :mean_logprob
        scores = [getproperty(row, field) for row in full.results]
        order = sortperm(scores; rev=true)
        for k in unique((1, rand(rng, eachindex(paths)), length(paths)))
            top = compare_calls(trace, paths, plan) do p
                LifeAI.top_hf_continuations(prompt, p; k, ranking)
            end
            @test top.indices == order[1:k]
            @test isequal(top.results, full.results[order[1:k]])
            empty!(top.results[1].token_ids)
        end

        # Keep only the first input index for each tied duplicate.
        chosen = unique(i -> paths[i], order)[1:2]
        margin = scores[chosen[1]] - scores[chosen[2]]
        min_margin = wider ? margin : nextfloat(margin)
        decision = compare_calls(trace, paths, plan) do p
            LifeAI.decide_hf_continuation(prompt, p; ranking, min_margin)
        end
        @test decision.indices == chosen
        @test isequal(decision.results, full.results[chosen])
        group = compare_calls(trace, paths, plan) do p
            LifeAI.decide_hf_continuation((prompt, partner), p; ranking, min_margin)
        end
        @test isequal(first(group.reports), decision)
        empty!(group.reports[2].results[1].token_ids)
        @test isequal(first(group.reports), decision)
        empty!(decision.results[1].token_ids)
        empty!(full.results[1].token_ids)
        @test all(i -> plan[i] == paths[i], eachindex(paths))
    end
end

@testset "Repeated scoring, ranking and distinct decisions" begin
    rng = Xoshiro(204)
    for trial in 1:96
        @testset "tree $trial" begin
            vocab = rand(rng, 2:13)
            paths = [[1], [2], [1]]
            for _ in 1:rand(rng, 4:36)
                prior = rand(rng, paths)
                prefix = prior[1:rand(rng, 0:length(prior))]
                path = [prefix; rand(rng, 1:vocab, rand(rng, 1:10))]
                push!(paths, path, copy(path), path[1:rand(rng, 1:length(path))])
            end
            shuffle!(rng, paths)
            table = if trial % 8 == 0
                zeros(Float64, vocab, 37)
            elseif trial % 3 == 0
                rand(rng, [-1000.0, -1.0, -0.0, 0.0, nextfloat(1.0), 1000.0], vocab, 37)
            else
                randn(rng, Float32, vocab, 37)
            end
            check_paths(rng, paths, table; wider=iseven(trial))
        end
    end
end

@testset "Wide ties and deep shared paths" begin
    rng = Xoshiro(1204)
    single = shuffle!(rng, [[mod1(i, 1024)] for i in 1:4096])
    check_paths(rng, single, zeros(1024, 1))
    prefix = fill(1, 16_384)
    deep = [[prefix; 3], prefix, [prefix; 2], copy(prefix), [prefix; 2; 1], [2]]
    check_paths(rng, deep, randn(rng, Float32, 3, 37); wider=true)
end
end
