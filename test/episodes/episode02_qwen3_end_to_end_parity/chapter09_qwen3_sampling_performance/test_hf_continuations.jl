using Test
using Random: Xoshiro
using Lux
import LifeAI
using LifeAI: GPTModel, load_hf_qwen3_tokenizer, score_hf_continuations, vocab_size

if !isdefined(@__MODULE__, :qwen3_tokenizer_fixture_payloads)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

# Full, uncached teacher forcing for each label separately. The last ID is
# predicted by the last input column and need not fit in the input itself.
function _ch199_reference(bundle, prompt_ids, ids)
    tokens = reshape([prompt_ids; ids[1:end-1]], :, 1)
    logits, _ = bundle.model(tokens, bundle.parameters, bundle.states)
    return map(eachindex(ids)) do i
        column = Float64.(logits[:, length(prompt_ids) + i - 1, 1])
        centered = column .- maximum(column)
        centered[ids[i]] - log(sum(exp, centered))
    end
end

@testset "Continuation scores share prefixes and preserve input order" begin
    mktempdir() do path
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(path))
        model = GPTModel(vocab_size(tokenizer), 8, 2, 1; max_seq_len=8, use_rope=true,
            norm_type=:rmsnorm, mlp_type=:swiglu, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(199), model)
        bundle = (; model, parameters, states, tokenizer)
        ids(s) = LifeAI.encode(tokenizer, s; add_special_tokens=false)
        labels = ["xy", "abcd", "ax", "a", "abc", "abcde", "abc", "xyza", "你好"]
        paths = ids.(labels)
        prompt = ids("hi")
        expected = [_ch199_reference(bundle, prompt, p) for p in paths]
        prefixes = Set(Tuple(p[1:i]) for p in paths for i in 1:length(p)-1)
        for cache in (:dynamic, :static), ranking in (:sum, :mean)
            actual = score_hf_continuations(bundle, "hi", labels; cache, ranking)
            @test actual == score_hf_continuations(bundle, prompt, paths; cache, ranking)
            @test actual.prompt_ids == prompt
            @test actual.decode_steps == length(prefixes)
            @test actual.ranking === ranking
            @test length(actual.results) == length(paths)
            for (i, result) in enumerate(actual.results)
                @test result.token_ids == paths[i]
                @test result.token_logprobs isa Vector{Float64}
                @test result.token_logprobs ≈ expected[i] atol=2e-5
                @test result.logprob == sum(result.token_logprobs)
                @test result.mean_logprob == result.logprob / length(paths[i])
            end
            scores = [sum(v) / (ranking === :mean ? length(v) : 1) for v in expected]
            @test actual.best_index == argmax(scores)
            @test actual.results[5] == actual.results[7]
            actual.results[5].token_ids[1] = 1
            actual.results[5].token_logprobs[1] = 0
            @test actual.results[7].token_ids == paths[5]
            @test actual.results[7].token_logprobs[1] < 0
        end
        # The prompt and a leading-space answer are always encoded separately.
        for cache in (:dynamic, :static)
            out = score_hf_continuations(bundle, "h", ("i", " i"); cache)
            @test out.prompt_ids == ids("h")
            @test first(out.results).token_ids == ids("i")
            @test last(out.results).token_ids == ids(" i")
            @test [out.prompt_ids; first(out.results).token_ids] != ids("hi")
            one = score_hf_continuations(bundle, fill(2, 8), [[3], [3]]; cache)
            @test one.best_index == 1
            @test one.decode_steps == 0
            @test_throws ArgumentError score_hf_continuations(bundle, fill(2, 8), [[3, 4]]; cache)
        end
        for bad in ([], [1, 2], [""], [Int[]], [(true,)], [[1.0]], [[0]],
                    [[vocab_size(tokenizer) + 1]], [[big(2)^72]], "abc")
            @test_throws ArgumentError score_hf_continuations(bundle, "hi", bad)
        end
        @test_throws ArgumentError score_hf_continuations(bundle, "", labels)
        @test_throws ArgumentError score_hf_continuations(bundle, "hi", labels; cache=:bad)
        @test_throws ArgumentError score_hf_continuations(bundle, "hi", labels; ranking=:bad)
    end
end

@testset "Ranking uses full probabilities and never generates an extra EOS" begin
    # The second first-token probability is larger. Its two-token completion
    # has lower total likelihood but higher geometric mean than token 1.
    root = reshape(log.([0.49, 0.51]), :, 1, 1)
    candidates = [(2, 1), (1,), (2, 1)]
    for ranking in (:sum, :mean)
        calls = Int[]
        function advance(id, depth)
            push!(calls, id)
            return zeros(2, 1, 1), depth + 1
        end
        prep = LifeAI._hf_prepare_continuations(candidates, 2; ranking)
        scored = LifeAI._hf_score_continuations(advance, [1], prep, root, 0)
        @test calls == [2]
        @test scored.best_index == (ranking === :sum ? 2 : 1)
        @test scored.results[1].logprob ≈ log(0.51 * 0.5)
        @test scored.results[2].logprob ≈ log(0.49)
    end
    # The traversal uses an explicit stack, including for a long unary path.
    long = fill(2, 4096)
    prep = LifeAI._hf_prepare_continuations([long, [2]], 2)
    empty!(long)
    scored = LifeAI._hf_score_continuations((_, state) -> (root, state), [1], prep, root, nothing)
    @test scored.decode_steps == 4095
    @test scored.results[1].logprob ≈ 4096 * log(0.51)
    @test_throws DimensionMismatch LifeAI._hf_score_continuations(
        identity, [1], prep, zeros(3, 1, 1), nothing)
    @test_throws ArgumentError LifeAI._hf_score_continuations(
        identity, [1], prep, reshape([NaN, 2.0], 2, 1, 1), nothing)
end
