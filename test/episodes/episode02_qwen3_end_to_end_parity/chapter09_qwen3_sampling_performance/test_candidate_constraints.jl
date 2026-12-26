using Test
using Random: Xoshiro
using Lux
import LifeAI
using LifeAI: prepare_hf_candidates, generate_hf_text, score_hf_continuations

if !isdefined(@__MODULE__, :qwen3_tokenizer_fixture_payloads)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

@testset "Prepared candidates share one trie and independent generation cursors" begin
    input = [[6, 7], [2, 4], [2, 5, 3], [2, 4]]
    paths = deepcopy(input)
    plan = prepare_hf_candidates(input; vocab_size=7)
    foreach(empty!, input)
    empty!(input)
    empty!(plan[1])
    @test length(plan) == length(paths) && plan.longest == 3

    # Race the first build, then interleave different branches even when
    # running with one Julia thread. Every policy owns its own score buffer.
    tasks = map(1:12) do i
        Threads.@spawn begin
            policy = LifeAI._hf_token_policy(7; allowed_token_sequences=plan)
            cursor = LifeAI._hf_sequence_cursor(policy, 3, Int[])
            path = paths[mod1(i, length(paths))]
            choices = Vector{Int}[]
            finished = Bool[]
            for id in path
                push!(choices, copy(LifeAI._hf_step_policy(policy, cursor).allowed_token_ids))
                yield()
                push!(finished, LifeAI._hf_advance_sequence!(cursor, id))
            end
            (; policy, choices, finished, path)
        end
    end
    runs = fetch.(tasks)
    trie = LifeAI._hf_token_trie(plan, 7)
    @test all(run.policy.allowed_token_sequences === trie for run in runs)
    @test all(run.policy.scores !== first(runs).policy.scores for run in runs[2:end])
    for run in runs
        expected = [sort(unique(p[d] for p in paths if length(p) >= d &&
            p[1:d-1] == run.path[1:d-1])) for d in eachindex(run.path)]
        @test run.choices == expected
        @test run.finished == [i == length(run.path) for i in eachindex(run.path)]
    end
    @test [plan[i] for i in 1:length(plan)] == paths
    @test_throws ArgumentError LifeAI._hf_token_trie(plan, 6)
    @test LifeAI._hf_token_trie(plan, 7) === trie
end

@testset "Prepared constraints match raw ID paths and validate each request" begin
    mktempdir() do directory
        tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        model = LifeAI.GPTModel(LifeAI.vocab_size(tokenizer), 8, 2, 1;
            max_seq_len=8, tie_embeddings=true)
        parameters, states = Lux.setup(Xoshiro(204), model)
        fill!(parameters.token_embedding.weight, 0)
        bundle = (; model, parameters, states, tokenizer)
        ids(s) = LifeAI.encode(tokenizer, s; add_special_tokens=false)
        labels = ["xy", "ab", "ace", "ab"]
        paths = ids.(labels)
        plan = prepare_hf_candidates(bundle, labels)
        empty!(labels)
        a, b, c = ids("abc")
        x, y = ids("xy")
        generate(sequences; kw...) = generate_hf_text(bundle, "hi"; max_new_tokens=3,
            allowed_token_sequences=sequences, strategy=:greedy, kw...)
        for cache in (:full, :dynamic, :static)
            for options in ((; logit_bias=Dict(x => 1)),
                            (; strategy=:sample, temperature=1, top_k=10, top_p=1,
                               sample_uniforms=[0.2, 0.8, 0.1], capture_distribution=true))
                raw = generate(paths; cache, top_logprobs=2, options...)
                actual = generate(plan; cache, top_logprobs=2, options...)
                @test actual.generated_ids == raw.generated_ids
                @test actual.trace == raw.trace
                @test actual.stop_reason === :sequence
                @test actual.completion == (actual.strategy === :sample ? "ace" : "xy")
            end
        end
        @test generate(plan; stop_token_ids=[b]).stop_reason === :eos
        @test generate(plan; stop_strings="b").completion == "a"
        @test generate(plan; on_text=s -> :stop).generated_ids == [a]
        @test isempty(generate(plan; max_new_tokens=0).generated_ids)
        @test_throws ArgumentError generate(plan; max_new_tokens=2)
        @test_throws ArgumentError generate(plan; stop_token_ids=[c])
        @test_throws ArgumentError generate(plan; allowed_token_ids=[x, y])
        @test generate(plan).generated_ids == [a, b]

        # Prefix conflicts belong to generation, even if scoring already
        # sorted the same labels and a previous build attempt failed.
        conflicting = prepare_hf_candidates(bundle, ["ab", "a", "ab"])
        before = score_hf_continuations(bundle, "hi", conflicting)
        @test_throws ArgumentError generate(conflicting)
        @test_throws ArgumentError generate(conflicting; max_new_tokens=0)
        @test score_hf_continuations(bundle, "hi", conflicting) == before
    end
end
