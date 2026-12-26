# Standalone CPU test, no model weights required.
module Chapter203Decisions
using Test
using Random: Xoshiro, shuffle!
import LifeAI

struct LabelTokenizer
    first_id::Int
end
LifeAI.encode(t::LabelTokenizer, s::AbstractString; add_special_tokens=false) =
    [t.first_id, s == "a" ? 1 : 2]

# Reuse the logits buffer. Each prefix maps to a deterministic column in the
# table, so skipping an entire subtree cannot change the next distribution.
function make_prompt(table, calls; tokenizer=nothing)
    vocab, nodes = size(table)
    buffer = reshape(copy(table[:, 1]), :, 1, 1)
    function advance(id, parent)
        calls[] += 1
        child = mod1(5parent + id, nodes)
        copyto!(buffer, 1, table, (child - 1) * vocab + 1, vocab)
        return buffer, child
    end
    return LifeAI._hf_scoring_prompt(advance, [1], tokenizer, vocab, 12, buffer, 1)
end

@testset "Cross-prompt tokenization and padded output dimensions" begin
    calls = Ref(0)
    a = make_prompt(zeros(3, 2), calls; tokenizer=LabelTokenizer(1))
    b = make_prompt(zeros(5, 2), calls; tokenizer=LabelTokenizer(2))
    c = make_prompt(ones(5, 2), calls; tokenizer=LabelTokenizer(1))
    @test_throws ArgumentError LifeAI.decide_hf_continuation([a, b], ["a", "b"])
    @test_throws ArgumentError LifeAI.decide_hf_continuation([b, a], [[1, 2], [1, 4]])
    @test calls[] == 0
    pair = LifeAI.decide_hf_continuation((a, c), ["a", "b"])
    @test pair.decode_steps == calls[] == 2
    @test pair.reason === :tie
    @test pair.reports[2] == LifeAI.decide_hf_continuation(c, ["a", "b"])
end

@testset "Decisions vs exhaustive consensus across random prompt groups" begin
    rng = Xoshiro(203)
    calls = Ref(0)
    for trial in 1:128
        vocab = rand(rng, 2:11)
        prompts = map(1:3) do i
            width = vocab + i - 1
            table = trial % 8 == 0 ? zeros(width, 37) :
                rand(rng, [-1000.0, -2.0, -0.1, 0.0, 1.0, 5.0, 1000.0], width, 37)
            make_prompt(table, calls)
        end
        paths = [[1], [2]]
        for _ in 1:rand(rng, 3:32)
            path = rand(rng, 1:vocab, rand(rng, 2:12))
            push!(paths, path, copy(path), path[1:rand(rng, 1:length(path))])
        end
        shuffle!(rng, paths)
        for ranking in (:sum, :mean)
            full = [LifeAI.score_hf_continuations(p, paths; ranking) for p in prompts]
            threshold = minimum(LifeAI.continuation_consensus(full).margins)
            min_margin = iseven(trial) ? threshold : nextfloat(threshold)
            expected = LifeAI.continuation_consensus(full; min_margin)
            calls[] = 0
            group = LifeAI.decide_hf_continuation(prompts, paths; ranking, min_margin)
            @test group.reason === expected.reason
            @test group.best_index === expected.best_index
            @test group.winners == expected.winners
            @test group.margins == expected.margins
            @test group.decode_steps == calls[] <= sum(r -> r.decode_steps, full)
            field = ranking === :sum ? :logprob : :mean_logprob
            for (report, scores) in zip(group.reports, full)
                order = sortperm([getproperty(row, field) for row in scores.results]; rev=true)
                pair = unique(i -> paths[i], order)[1:2]
                @test report.indices == pair
                @test report.results == scores.results[pair]
            end
        end
    end
end
end
