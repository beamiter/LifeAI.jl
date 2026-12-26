using Test
using BFloat16s: BFloat16
using Random: Xoshiro
using Lux
import LifeAI
using LifeAI: GPTModel, HFScoringPrompt, load_hf_qwen3_tokenizer, prepare_hf_scoring,
    score_hf_continuations, vocab_size

if !isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Reusable Qwen3 prompts preserve the original scoring root" begin
    mktempdir() do dir
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir))
        model = GPTModel(vocab_size(tokenizer), 16, 4, 2; max_seq_len=12,
            num_kv_heads=2, use_qk_norm=true, norm_type=:rmsnorm, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(201), model)
        bundle = (; model, parameters, states, tokenizer)
        ids(s) = LifeAI.encode(tokenizer, s; add_special_tokens=false)
        label_sets = (["a", "b", "a"], ["xyza", "xyz", "ax", "a", "xyz"],
                      ["你好", " i", "ab", "i"], ["xyza", "xy", "xya"])
        for cache in (:dynamic, :static)
            original = ids("hi!")
            input = copy(original)
            prompt = prepare_hf_scoring(bundle, input; max_candidate_tokens=Int32(6), cache)
            @test prompt isa HFScoringPrompt
            @test sprint(show, prompt) ==
                "HFScoringPrompt(prompt_tokens=$(length(original)), max_candidate_tokens=6)"
            empty!(input)
            for (i, labels) in enumerate(label_sets)
                ranking = isodd(i) ? :sum : :mean
                expected = score_hf_continuations(bundle, original, labels; cache, ranking)
                actual = score_hf_continuations(prompt, labels; ranking)
                @test actual == expected
                @test score_hf_continuations(prompt, ids.(labels); ranking) == expected
                fill!(actual.prompt_ids, 0)
                fill!(actual.results[1].token_ids, 0)
                fill!(actual.results[1].token_logprobs, NaN)
                @test score_hf_continuations(prompt, labels; ranking) == expected
            end
            @test_throws ArgumentError score_hf_continuations(prompt, ["x", "1234567"])
            @test_throws ArgumentError score_hf_continuations(prompt, [[0]])
            @test_throws ArgumentError score_hf_continuations(prompt, ["a"]; ranking=:unknown)
            @test score_hf_continuations(prompt, first(label_sets)) ==
                score_hf_continuations(bundle, "hi!", first(label_sets); cache)
            # The prompt and candidate are tokenized separately. Encoding
            # them together would turn "hi" into a single merged token.
            boundary = prepare_hf_scoring(bundle, "h"; max_candidate_tokens=1, cache)
            @test score_hf_continuations(boundary, ["i"]).prompt_ids == ids("h")
            full = fill(1, model.max_seq_len)
            edge = prepare_hf_scoring(bundle, full; max_candidate_tokens=1, cache)
            @test score_hf_continuations(edge, [[2], [3]]).decode_steps == 0
            no_transfer = _ -> error("unexpected device transfer")
            @test_throws ArgumentError prepare_hf_scoring(bundle, full;
                max_candidate_tokens=2, cache, device=no_transfer)
        end
        for bad in (0, -1, true, 2.5, big(2)^80, nothing, 1_000_001)
            @test_throws ArgumentError prepare_hf_scoring(bundle, "h"; max_candidate_tokens=bad)
        end
        @test_throws ArgumentError prepare_hf_scoring(bundle, ""; max_candidate_tokens=1)
        @test_throws ArgumentError prepare_hf_scoring(bundle, [0]; max_candidate_tokens=1)
        @test_throws ArgumentError prepare_hf_scoring(bundle, "h"; max_candidate_tokens=1, cache=:full)
    end
end

@testset "First-token snapshots, isolation and failure recovery" begin
    # All decodes write to the same buffer, including the first output.
    logits = reshape(log.([0.2, 0.3, 0.5]), :, 1, 1)
    prompt_ids = [2]
    calls, busy, fail = Ref(0), Ref(false), Ref(false)
    function advance(id, depth)
        busy[] && error("overlapping mutable decodes")
        busy[] = true
        try
            calls[] += 1
            yield()
            fail[] && error("interrupted decode")
            logits[:, 1, 1] .= [id, depth, -1]
            return logits, depth + 1
        finally
            busy[] = false
        end
    end
    prompt = LifeAI._hf_scoring_prompt(advance, prompt_ids, nothing, 3, 3, logits, 1)
    fill!(logits, NaN)
    empty!(prompt_ids)
    singles = [[1], [3], [2], [3]]
    initial = score_hf_continuations(prompt, singles)
    @test initial.prompt_ids == [2]
    @test initial.best_index == 2
    @test initial.decode_steps == calls[] == 0
    @test [r.logprob for r in initial.results] ≈ log.([0.2, 0.5, 0.3, 0.5])
    @test initial.results[2].token_ids !== initial.results[4].token_ids
    @test initial.results[2].token_logprobs !== initial.results[4].token_logprobs
    @test_throws ArgumentError score_hf_continuations(prompt, ["a"])
    @test_throws ArgumentError score_hf_continuations(prompt, [[1, 3], [1, 2, 2, 3]])
    @test calls[] == 0
    paths = [[1, 2, 3], [2, 1], [1], [1, 2, 2]]
    expected = score_hf_continuations(prompt, paths)
    @test expected.decode_steps == calls[] == 3
    fail[] = true
    @test_throws ErrorException score_hf_continuations(prompt, paths)
    fail[] = false
    jobs = [Threads.@spawn score_hf_continuations(prompt, paths) for _ in 1:8]
    @test all(==(expected), fetch.(jobs))
    @test calls[] == 3 + 1 + 8 * 3
    @test score_hf_continuations(prompt, singles) == initial
end

@testset "BF16 prompt snapshots survive decoder buffer reuse" begin
    logits = reshape(BFloat16[0, 1, 2], 3, 1, 1)
    prompt = LifeAI._hf_scoring_prompt(nothing, 2:2, nothing, 3, 1, logits, 1)
    fill!(logits, BFloat16(NaN))
    scored = score_hf_continuations(prompt, [[3], [2], [1]])
    @test scored.prompt_ids == [2]
    @test scored.best_index == 1
    @test [row.logprob for row in scored.results] ≈ [2, 1, 0] .- log(sum(exp, 0:2))
end
