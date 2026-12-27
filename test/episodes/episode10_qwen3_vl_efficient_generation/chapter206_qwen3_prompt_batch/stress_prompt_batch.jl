# Standalone CPU stress test. Run with julia --project=. and this file's path.
module Chapter206PromptBatch
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

# Each decoder overwrites its own output buffer. Recording the prompt as
# well as each edge distinguishes repeated requests from skipped branches.
function synthetic_prompt(table, tag, limit, visits)
    width, columns = size(table)
    buffer = reshape(copy(table[:, 1]), :, 1, 1)
    function advance(id, parent)
        push!(visits, (tag, parent, id))
        child = mod1((5 + tag) * parent + id, columns)
        copyto!(buffer, 1, table, (child - 1) * width + 1, width)
        return buffer, child
    end
    return LifeAI._hf_scoring_prompt(advance, [tag], nothing, width, limit, buffer, 1)
end

function compare_batch(f, prompts, paths, plan, visits; kwargs...)
    empty!(visits)
    expected = [f(p, paths; kwargs...) for p in prompts]
    trace = copy(visits)
    @test sum(r -> r.decode_steps, expected) == length(trace)
    for candidates in (paths, plan)
        empty!(visits)
        reports = f(prompts, candidates; kwargs...)
        @test reports isa Vector
        @test isequal(reports, expected)
        @test visits == trace

        # The final request repeats the first. Mutating all of its peer's
        # arrays must leave it, the other prompts and both inputs intact.
        first_report = first(reports)
        empty!(first_report.prompt_ids)
        haskey(first_report, :indices) && empty!(first_report.indices)
        for row in first_report.results
            empty!(row.token_ids)
            empty!(row.token_logprobs)
        end
        empty!(first_report.results)
        @test isequal(reports[2:end], expected[2:end])
        @test collect(plan) == paths
        @test isequal(f(first(prompts), candidates; kwargs...), first(expected))
    end
end

function check_paths(rng, prompts, paths, visits)
    plan = LifeAI.prepare_hf_candidates(first(prompts), paths)
    for ranking in (:sum, :mean)
        compare_batch(LifeAI.score_hf_continuations, prompts, paths, plan, visits; ranking)
        for distinct in (false, true)
            n = distinct ? length(unique(paths)) : length(paths)
            for k in unique((1, rand(rng, 1:n), n))
                compare_batch(LifeAI.top_hf_continuations, prompts, paths, plan, visits;
                              ranking, k, distinct)
            end
        end
    end
end

@testset "Prompt batches match independent requests and decoder visits" begin
    rng = Xoshiro(206)
    visits = NTuple{3,Int}[]
    for trial in 1:64
        @testset "tree $trial" begin
            vocab = rand(rng, 2:13)
            paths = [[1], [1], [2]]
            for _ in 1:rand(rng, 3:24)
                path = rand(rng, 1:vocab, rand(rng, 2:9))
                push!(paths, path, copy(path), path[1:rand(rng, 1:length(path)-1)])
            end
            shuffle!(rng, paths)
            width = vocab + rand(rng, 1:4)
            table = trial % 4 == 0 ? zeros(vocab, 31) :
                rand(rng, [-1000.0, -1.0, 0.0, 1.0, 1000.0], vocab, 31)
            a = synthetic_prompt(table, 1, maximum(length, paths), visits)
            b = synthetic_prompt(randn(rng, Float32, width, 37), 2, 12, visits)
            prompts = iseven(trial) ? (a, b, a) : [b, a, b]
            check_paths(rng, prompts, paths, visits)
        end
    end

    a = synthetic_prompt(zeros(128, 1), 1, 2, visits)
    b = synthetic_prompt(randn(rng, Float32, 131, 1), 2, 2, visits)
    check_paths(rng, [a, b, a], shuffle!(rng, [[mod1(i, 128)] for i in 1:512]), visits)
    check_paths(rng, (b, a, b), fill([1, 2], 32), visits)
end

@testset "A late invalid prompt fails before any decoder call" begin
    visits = NTuple{3,Int}[]
    good = synthetic_prompt(zeros(4, 3), 1, 2, visits)
    narrow = synthetic_prompt(zeros(3, 3), 2, 2, visits)
    short = synthetic_prompt(zeros(4, 3), 3, 1, visits)
    paths = [[1, 2], [1, 4], [1, 2]]
    for prompts in ((good, good, short), [good, good, narrow])
        for candidates in (paths, LifeAI.prepare_hf_candidates(good, paths))
            @test_throws ArgumentError LifeAI.score_hf_continuations(prompts, candidates)
            @test_throws ArgumentError LifeAI.top_hf_continuations(prompts, candidates;
                k=2, distinct=true)
            @test isempty(visits)
        end
    end
end
end
