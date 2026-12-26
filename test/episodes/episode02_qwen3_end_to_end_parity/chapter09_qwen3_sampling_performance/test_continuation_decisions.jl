using Test
using Random: Xoshiro
using Lux
import LifeAI
using LifeAI: GPTModel, load_hf_qwen3_tokenizer, prepare_hf_scoring, vocab_size,
    decide_hf_continuation, score_hf_continuations, top_hf_continuations,
    continuation_consensus

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

function _ch203_compare_decisions(prompts, paths; ranking=:sum, min_margin=0)
    full = [score_hf_continuations(prompt, paths; ranking) for prompt in prompts]
    expected = continuation_consensus(full; min_margin)
    decision = decide_hf_continuation(prompts, paths; ranking, min_margin)
    @test decision.best_index === expected.best_index
    @test decision.reason === expected.reason
    @test decision.winners == expected.winners
    @test decision.margins == expected.margins
    @test decision.decode_steps == sum(row -> row.decode_steps, decision.reports)
    field = ranking === :sum ? :logprob : :mean_logprob
    for (i, (report, scored)) in enumerate(zip(decision.reports, full))
        order = sortperm(scored.results; by=row -> getproperty(row, field), rev=true)
        pair = unique(index -> scored.results[index].token_ids, order)[1:2]
        @test report.indices == pair
        @test report.results == scored.results[pair]
        @test report.prompt_ids == scored.prompt_ids
        @test report.ranking === ranking
        @test report.margin == expected.margins[i]
        @test report.decode_steps <= scored.decode_steps
        @test report == decide_hf_continuation(prompts[i], paths; ranking, min_margin)
    end
    return decision
end

@testset "Distinct text decisions and exact static scoring capacity" begin
    mktempdir() do dir
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = GPTModel(vocab_size(tokenizer), 16, 4, 2; max_seq_len=128,
            num_kv_heads=2, use_qk_norm=true, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(203), model)
        bundle = (; model, tokenizer, parameters, states)
        ids(s) = LifeAI.encode(tokenizer, s; add_special_tokens=false)
        labels = Any["a", "a", "ab", ids("a"), "xy", "xyz", ids("xyz"), " i", "你好"]
        inputs = ("hi!", "hi", "test")
        prompts = [prepare_hf_scoring(bundle, text; cache, max_candidate_tokens=6)
                   for (text, cache) in zip(inputs, (:static, :dynamic, :static))]
        for i in (1, 3)
            cache = first(prompts[i].root)
            @test cache.max_seq_len == length(ids(inputs[i])) + 5
            @test all(layer -> size(layer.keys, 3) == cache.max_seq_len, cache.layers)
            @test cache.model_max_seq_len == 128
        end
        for ranking in (:sum, :mean)
            results = _ch203_compare_decisions(prompts, labels; ranking)
            for cache in (:dynamic, :static)
                @test decide_hf_continuation(bundle, inputs[1], labels; cache, ranking) ==
                    results.reports[1]
            end
            @test_throws ArgumentError continuation_consensus(results.reports)
        end
        # Validation, including deduplication after tokenization, precedes
        # any device allocation or prefill.
        no_device = _ -> error("unexpected device transfer")
        for paths in ([], ["a"], Any["hi", ids("hi")], [[1], [0]], [[1], fill(2, 130)])
            @test_throws ArgumentError decide_hf_continuation(bundle, "hi", paths;
                cache=:static, device=no_device)
        end
        @test_throws ArgumentError decide_hf_continuation(bundle, "hi", labels;
            ranking=:other, device=no_device)
        @test_throws ArgumentError decide_hf_continuation(bundle, "hi", labels;
            min_margin=-1, device=no_device)
        @test_throws ArgumentError decide_hf_continuation(prompts[1], [[1], fill(2, 7)])
        full = prepare_hf_scoring(bundle, fill(1, 128); max_candidate_tokens=1, cache=:static)
        @test decide_hf_continuation(full, [[1], [2]]).decode_steps == 0
    end
end

@testset "Decision margins, disagreements and independent reports" begin
    calls = Threads.Atomic{Int}(0)
    function make_prompt(raw; limit=4)
        logits = reshape(copy(raw), :, 1, 1)
        function advance(id, parent)
            Threads.atomic_add!(calls, 1)
            yield()
            logits[:, 1, 1] .= [0.0, -1000.0, -1000.0]
            return logits, parent + 1
        end
        return LifeAI._hf_scoring_prompt(advance, [1], nothing, 3, limit, logits, 1)
    end
    strong = make_prompt([5.0, 1.0, -10.0])
    weak = make_prompt([0.25, 0.0, -2.0])
    reversed = make_prompt([1.0, 2.0, -1.0])
    tied = make_prompt([1.0, 1.0, -2.0])
    labels = [[3, 1, 1], [1], [1], [2], [2], [1]]
    top = top_hf_continuations(strong, labels; k=2)
    @test top.indices == [2, 3]
    chosen = decide_hf_continuation(strong, labels)
    @test chosen.indices == [2, 4]
    @test chosen.best_index == 2
    @test chosen.decode_steps == calls[] == 0
    first_two = _ch203_compare_decisions((strong, weak), labels)
    @test first_two.reason === :accepted
    @test first_two.reports[1].results[1].token_ids !== first_two.reports[2].results[1].token_ids
    empty!(first_two.reports[1].results[1].token_ids)
    @test first_two.reports[2].results[1].token_ids == [1]
    @test labels[2] == [1]
    threshold = last(first_two.margins)
    @test _ch203_compare_decisions((strong, weak), labels; min_margin=threshold).reason === :accepted
    @test _ch203_compare_decisions([strong, weak], labels;
        min_margin=nextfloat(threshold)).reason === :low_margin
    @test _ch203_compare_decisions([strong, reversed], labels; min_margin=10).reason === :disagreement
    @test _ch203_compare_decisions((strong, reversed, tied), labels; min_margin=10).reason === :tie
    @test _ch203_compare_decisions([strong], labels; ranking=:mean).reason === :accepted
    @test_throws ArgumentError decide_hf_continuation(make_prompt(
        [floatmax(Float64), -floatmax(Float64), -1.0]), [[1], [2]])

    deep = [[1, 1], [2, 1, 1], [3], [1, 1]]
    start = calls[]
    for margin in (-1, Inf, NaN, true, "2", nothing)
        @test_throws ArgumentError decide_hf_continuation(strong, deep; min_margin=margin)
    end
    @test_throws ArgumentError decide_hf_continuation([], deep)
    @test_throws ArgumentError decide_hf_continuation([strong, nothing], deep)
    @test_throws ArgumentError decide_hf_continuation([strong, make_prompt(zeros(3); limit=1)], deep)
    @test calls[] == start
    expected = decide_hf_continuation((strong, weak), deep; ranking=:mean)
    jobs = [Threads.@spawn decide_hf_continuation((strong, weak), deep; ranking=:mean) for _ in 1:8]
    @test all(==(expected), fetch.(jobs))
end
