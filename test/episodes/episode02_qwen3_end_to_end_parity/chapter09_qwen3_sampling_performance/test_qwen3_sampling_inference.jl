using Test
using Random: Xoshiro
using Lux
using JSON3
import LifeAI
using LifeAI:
    GPTModel,
    HFQwen3GenerationConfig,
    RoPE,
    apply_rope,
    generate_hf_text,
    hf_generation_config,
    load_hf_qwen3_tokenizer,
    load_hf_qwen3_bundle,
    load_safetensors,
    vocab_size

if !isdefined(@__MODULE__, :qwen3_tokenizer_fixture_payloads)
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
end

const _QWEN3_SAMPLING_MODEL_DIR = get(ENV, "LIFEAI_QWEN3_MODEL_DIR", "")
const _QWEN3_SAMPLING_REFERENCE_DIR = get(ENV, "LIFEAI_QWEN3_SAMPLING_REFERENCE_DIR", "")

if !isempty(_QWEN3_SAMPLING_MODEL_DIR) && !isempty(_QWEN3_SAMPLING_REFERENCE_DIR)
    @testset "Qwen3-0.6B official sampling integration" begin
        reference = JSON3.read(read(joinpath(_QWEN3_SAMPLING_REFERENCE_DIR, "reference.json"), String))
        tensors = load_safetensors(joinpath(_QWEN3_SAMPLING_REFERENCE_DIR, "reference.safetensors"))
        uniforms = Float32.(reference["uniforms"])
        bundle = load_hf_qwen3_bundle(
            _QWEN3_SAMPLING_MODEL_DIR;
            max_seq_len=length(reference["prompt_ids_0_based"]) + length(uniforms),
            revision=String(reference["revision"]),
        )
        result = generate_hf_text(
            bundle,
            String(reference["prompt"]);
            cache=:dynamic,
            max_new_tokens=length(uniforms),
            strategy=:config,
            sample_uniforms=uniforms,
            capture_logits=true,
            capture_distribution=true,
        )
        @test bundle.tokenizer.generation_config_sha256 ==
              String(reference["generation_config_sha256"])
        @test result.prompt_ids .- 1 == Int.(reference["prompt_ids_0_based"])
        @test result.generated_ids .- 1 == Int.(reference["generated_ids_0_based"])
        @test result.completion == String(reference["completion"])
        @test String(result.stop_reason) == String(reference["stop_reason"])
        @test any(step -> step.candidate_count > 1, result.trace)

        for (actual, expected) in zip(result.trace, reference["steps"])
            @test actual.hf_token_id == Int(expected["token_id_0_based"])
            @test actual.distribution.hf_token_ids == Int.(expected["candidate_ids_0_based"])
            @test isapprox(
                actual.logits,
                tensors[String(expected["logits_key"])];
                atol=5.0f-3,
                rtol=5.0f-4,
            )
            @test isapprox(
                actual.distribution.logits,
                tensors[String(expected["filtered_logits_key"])];
                atol=5.0f-3,
                rtol=5.0f-4,
            )
            @test isapprox(
                actual.distribution.probabilities,
                tensors[String(expected["probabilities_key"])];
                atol=1.0f-5,
                rtol=1.0f-4,
            )
        end
    end
else
    @info "Skipping Qwen3 sampling and inference integration; set LIFEAI_QWEN3_MODEL_DIR and LIFEAI_QWEN3_SAMPLING_REFERENCE_DIR"
end

@testset "Qwen3 generation config contract" begin
    source_eos_ids = Int32[261, 259]
    direct = HFQwen3GenerationConfig(
        Int32(259),
        source_eos_ids,
        big(259),
        true,
        Float64(0.6),
        Int128(20),
        Float64(0.95),
        SubString("v4.51.0", 2),
    )
    @test direct.bos_id === 259
    @test direct.eos_ids == [261, 259]
    @test direct.eos_ids isa Vector{Int}
    @test direct.pad_id === 259
    @test direct.do_sample === true
    @test direct.temperature === 0.6f0
    @test direct.top_k === 20
    @test direct.top_p === 0.95f0
    @test direct.transformers_version == "4.51.0"
    source_eos_ids[1] = 1
    @test direct.eos_ids == [261, 259]
    empty!(direct.eos_ids)
    @test direct.eos_ids == [261, 259]
    @test getfield(direct, :eos_ids) == (261, 259)

    minimum_temperature = HFQwen3GenerationConfig(
        1,
        [1],
        1,
        false,
        nextfloat(0.0f0),
        1,
        1.0f0,
        "boundary",
    )
    @test minimum_temperature.temperature == nextfloat(0.0f0)
    maximum_temperature = HFQwen3GenerationConfig(
        1,
        [1],
        1,
        false,
        floatmax(Float32),
        1,
        1.0f0,
        "boundary",
    )
    @test maximum_temperature.temperature == floatmax(Float32)

    too_large = big(typemax(Int)) + 1
    huge_real = big(10)^1_000
    valid_fields = (259, [261, 259], 259, true, 0.6, 20, 0.95, "4.51.0")
    for field in (1, 3), invalid_id in (true, 1.0, 0, -1, too_large)
        invalid = Base.setindex(valid_fields, invalid_id, field)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_eos in (
        (),
        Int[],
        reshape([261, 259], 1, :),
        [261, 261],
        Any[261, true],
        Any[261, 1.0],
        Any[261, 0],
        Any[261, -1],
        Any[261, too_large],
    )
        invalid = Base.setindex(valid_fields, invalid_eos, 2)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_do_sample in (0, 1, :yes, nothing)
        invalid = Base.setindex(valid_fields, invalid_do_sample, 4)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_temperature in (
        true,
        0,
        -1,
        NaN,
        Inf,
        BigFloat("1e-1000"),
        huge_real,
    )
        invalid = Base.setindex(valid_fields, invalid_temperature, 5)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_top_k in (true, 1.0, 0, -1, too_large)
        invalid = Base.setindex(valid_fields, invalid_top_k, 6)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_top_p in (
        true,
        0,
        -1,
        nextfloat(1.0),
        BigFloat(1) + eps(BigFloat),
        1.1,
        NaN,
        Inf,
    )
        invalid = Base.setindex(valid_fields, invalid_top_p, 7)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end
    for invalid_version in ("", :version, nothing)
        invalid = Base.setindex(valid_fields, invalid_version, 8)
        @test_throws ArgumentError HFQwen3GenerationConfig(invalid...)
    end

    mktempdir() do directory
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        config = hf_generation_config(tokenizer)
        @test config.bos_id == 259
        @test config.eos_ids == [261, 259]
        @test config.pad_id == 259
        @test config.do_sample
        @test config.temperature == 0.6f0
        @test config.top_k == 20
        @test config.top_p == 0.95f0
        @test config.transformers_version == "4.51.0"

        empty!(tokenizer.eos_ids)
        empty!(tokenizer.generation.eos_ids)
        @test tokenizer.eos_ids == [261, 259]
        @test tokenizer.generation.eos_ids == [261, 259]
        push!(config.eos_ids, 1)
        @test hf_generation_config(tokenizer).eos_ids == [261, 259]
    end

    mutations = [
        payloads -> (payloads.generation_config["do_sample"] = "true"),
        payloads -> (payloads.generation_config["temperature"] = 0.0),
        payloads -> (payloads.generation_config["top_k"] = 0),
        payloads -> (payloads.generation_config["top_p"] = 1.1),
        payloads -> (payloads.generation_config["top_p"] = nextfloat(1.0)),
        payloads -> (payloads.generation_config["transformers_version"] = ""),
        payloads -> (payloads.generation_config["min_p"] = 0.1),
    ]
    for mutate! in mutations
        mktempdir() do directory
            payloads = qwen3_tokenizer_fixture_payloads()
            mutate!(payloads)
            write_qwen3_tokenizer_fixture(directory; payloads)
            @test_throws ArgumentError load_hf_qwen3_tokenizer(directory)
        end
    end
end

@testset "temperature, top-k, and top-p semantics" begin
    logits = Float32[4, 3, 2, 1]
    filtered, probabilities = LifeAI._sampling_distribution(
        logits;
        temperature=1.0f0,
        top_k=3,
        top_p=0.7f0,
    )
    @test findall(isfinite, filtered) == [1, 2]
    expected = exp.(Float32[4, 3])
    expected ./= sum(expected)
    @test probabilities[1:2] ≈ expected atol = 1.0f-7
    @test probabilities[3:4] == [0.0f0, 0.0f0]

    rng = Xoshiro(9)
    @test LifeAI._sample_token(
        logits,
        rng;
        top_k=3,
        top_p=0.7f0,
        sample_uniform=0.2f0,
    ) == 1
    @test LifeAI._sample_token(
        logits,
        rng;
        top_k=3,
        top_p=0.7f0,
        sample_uniform=0.9f0,
    ) == 2
    @test LifeAI._sample_categorical(Float32[0.6, 0.3999999, 0], 0.9999999) == 2
    @test_throws ArgumentError LifeAI._sample_categorical(zeros(Float32, 3), 0.5)
    @test_throws ArgumentError LifeAI._sample_categorical(Float32[], 0.5)
    @test_throws ArgumentError LifeAI._sample_categorical(Float32[0.5, NaN], 0.5)
    @test_throws ArgumentError LifeAI._sample_categorical(Float32[1.1, -0.1], 0.5)
    @test_throws ArgumentError LifeAI._sample_categorical(Float32[0.2, 0.2], 0.5)

    tied, _ = LifeAI._sampling_distribution(
        Float32[2, 1, 1, 0];
        top_k=2,
        top_p=1.0f0,
    )
    @test findall(isfinite, tied) == [1, 2]
    @test_throws ArgumentError LifeAI._sampling_distribution(logits; top_p=0)
    @test_throws ArgumentError LifeAI._sampling_distribution(logits; top_k=0)
    @test_throws ArgumentError LifeAI._sample_token(
        logits,
        rng;
        sample_uniform=1.0,
    )
    @test_throws ArgumentError LifeAI._sample_token(
        logits,
        rng;
        sample_uniform=false,
    )
end

@testset "Repetition penalty uses the sign, deduplicates and expires IDs" begin
    values = Float32[4, -2, 3, 0, -4]
    logits = reshape(copy(values), :, 1, 1)
    policy = LifeAI._hf_repetition_policy(2, 3, true)
    state = LifeAI._hf_repetition_history(policy, [5, 1, 1, 2])
    @test LifeAI._hf_repetition_scores(values, state) == Float32[2, -4, 3, 0, -4]
    id, first_step = LifeAI._hf_greedy_choice(logits, identity, true; repetition=state)
    @test id == 3
    @test first_step.penalized_count == 2
    @test first_step.logits == values
    # One 1 is still in the window after the first eviction.
    @test LifeAI._hf_repetition_scores(values, state) == Float32[2, -4, 1.5, 0, -4]
    LifeAI._hf_remember!(state, 5)
    @test LifeAI._hf_repetition_scores(values, state) == Float32[4, -4, 1.5, 0, -8]
    @test first_step.logits == vec(logits) == values
    @test LifeAI._hf_repetition_history(LifeAI._hf_repetition_policy(1, 2, true), [1]) === nothing

    reward = LifeAI._hf_repetition_history(LifeAI._hf_repetition_policy(0.5, nothing, true), [1, 2])
    @test LifeAI._hf_repetition_scores(values, reward) == Float32[8, -1, 3, 0, -4]
    state = LifeAI._hf_repetition_history(policy, [1, 1, 2])
    sampled, trace = LifeAI._hf_sample_choice(logits, identity, Xoshiro(193);
        repetition=state, temperature=0.5f0, top_k=2, top_p=1f0, sample_uniform=0.7,
        capture_logits=true, capture_distribution=true)
    @test sampled == 3
    @test trace.distribution.token_ids == [1, 3]
    @test trace.distribution.logits == Float32[4, 6]
    @test trace.sampled_probability ≈ 1 / (1 + exp(-2))
    @test trace.logits == vec(logits) == values
end

@testset "Qwen3 raw model log probabilities" begin
    greedy(values, n) = last(LifeAI._hf_greedy_choice(
        reshape(values, :, 1, 1), identity, false; top_logprobs=n))
    # Normalization must retain the mass of both huge maxima, and avoid
    # taking log(0) or overflowing the subtraction at the opposite extreme.
    m = floatmax(Float32)
    tied = greedy(Float32[m, -m, m], 3)
    @test tied.model_logprob ≈ -log(2)
    @test [x.token_id for x in tied.top_logprobs] == [1, 3, 2]
    @test [x.hf_token_id for x in tied.top_logprobs] == [0, 2, 1]
    @test tied.top_logprobs[3].logprob == -2 * Float64(m)
    @test greedy(Float32[0, -50], 0).model_logprob ≈ -exp(-50)
    @test greedy(Float32[17], 1).model_logprob == 0.0
    @test [x.token_id for x in greedy(Float32[-0.0, 0.0, 0.0], 2).top_logprobs] == [2, 3]

    # A penalty can make top-k=1 select a token outside the raw top 1.
    logits = reshape(Float32[4, 3, 0], :, 1, 1)
    state = LifeAI._hf_repetition_history(LifeAI._hf_repetition_policy(2, nothing, true), [1])
    id, sampled = LifeAI._hf_sample_choice(logits, identity, Xoshiro(194);
        repetition=state, temperature=0.25f0, top_k=1, top_p=0.5f0,
        top_logprobs=1, sample_uniform=0.5)
    @test id == 2
    @test sampled.sampled_probability == 1
    @test only(sampled.top_logprobs).token_id == 1
    @test sampled.model_logprob ≈ 3 - log(exp(4) + exp(3) + 1)
    @test only(sampled.top_logprobs).logprob ≈ sampled.model_logprob + 1
    @test vec(logits) == Float32[4, 3, 0]

    # The ranking workspace scales with the number of requested candidates.
    values = randn(Xoshiro(194), Float32, 32_768)
    reference = sortperm(values; rev=true)
    for n in (3, 17)
        @test [x.token_id for x in greedy(values, n).top_logprobs] == reference[1:n]
        @test (@allocated greedy(values, n)) < sizeof(values)
    end
end

@testset "Qwen3 greedy logits fail closed" begin
    logits = reshape(Float32[1, 4, 2], 3, 1, 1)
    token, trace = LifeAI._hf_greedy_choice(logits, identity, true)
    @test token == 2
    @test trace.top_logit == 4.0f0
    @test trace.second_token_id == 3
    @test trace.logits == Float32[1, 4, 2]

    for invalid in (NaN32, Inf32, -Inf32)
        invalid_logits = reshape(Float32[1, invalid, 2], 3, 1, 1)
        @test_throws ArgumentError LifeAI._hf_greedy_choice(
            invalid_logits,
            identity,
            false,
        )
    end
    overflowing = reshape(
        BigFloat[1, big(floatmax(Float32)) * 2, 2],
        3,
        1,
        1,
    )
    @test_throws ArgumentError LifeAI._hf_greedy_choice(
        overflowing,
        identity,
        false,
    )
    for invalid_shape in (
        zeros(Float32, 3, 1),
        zeros(Float32, 3, 0, 1),
        zeros(Float32, 3, 1, 2),
    )
        @test_throws DimensionMismatch LifeAI._hf_greedy_choice(
            invalid_shape,
            identity,
            false,
        )
    end
end

@testset "HF choice ranks raw logits and snapshots only requested traces" begin
    rng = Xoshiro(611)
    for values in (
        Float32[1], Float32[2, 2], Float32[1, 2, 3, 3, 2], Float32[3, 2, 3, 3],
        Float32[-0.0, 0.0, -0.0], Float64[1, nextfloat(1.0), 0.5],
        Float16.(rand(rng, -3:3, 513)), randn(rng, Float32, 4097),
    )
        order = sortperm(values; rev=true)
        top, runner_up = order[1], order[min(2, length(order))]
        # Only the last position participates, even if the prefix is nonfinite.
        logits = reshape(hcat(fill(eltype(values)(NaN), length(values)), values), :, 2, 1)
        chosen, greedy = LifeAI._hf_greedy_choice(logits, identity, false)
        @test chosen == top
        @test greedy.second_token_id == runner_up
        @test greedy.top_logit === Float32(values[top])
        @test greedy.logits === nothing

        opts = (; temperature=0.8f0, top_k=40, top_p=0.9f0, sample_uniform=0.85)
        sampled, compact = LifeAI._hf_sample_choice(logits, identity, rng; opts...)
        traced, full = LifeAI._hf_sample_choice(
            logits, identity, rng; opts..., capture_logits=true, capture_distribution=true,
        )
        @test sampled == traced
        @test compact == merge(full, (; logits=nothing, distribution=nothing))
        @test compact.second_token_id == runner_up
        @test compact.candidate_count == length(full.distribution.token_ids)
        @test issorted(full.distribution.token_ids)
        _, captured = LifeAI._hf_greedy_choice(logits, identity, true)
        fill!(logits, NaN)
        @test isequal(captured.logits, Float32.(values))
        @test isequal(full.logits, captured.logits)
    end

    logits = randn(rng, Float32, 32_768, 1, 1)
    LifeAI._hf_greedy_choice(logits, identity, false)
    bytes = @allocated LifeAI._hf_greedy_choice(logits, identity, false)
    @test bytes < sizeof(logits)

    # Finite survivors still count when all but one probability underflow.
    fill!(logits, -200f0)
    logits[end] = 0f0
    opts = (; temperature=1, top_k=40, top_p=1, sample_uniform=prevfloat(1.0),
            workspace=LifeAI._SamplingWorkspace())
    sampled, compact = LifeAI._hf_sample_choice(logits, identity, rng; opts...)
    traced, full = LifeAI._hf_sample_choice(logits, identity, rng;
        opts..., capture_distribution=true)
    @test sampled === traced && sampled === length(logits)
    @test compact.candidate_count == length(full.distribution.token_ids) == 40
    @test count(>(0), full.distribution.probabilities) == 1
end

@testset "Qwen3 generation length arithmetic is checked" begin
    model = GPTModel(
        17,
        8,
        2,
        1;
        max_seq_len=8,
        use_rope=true,
        norm_type=:rmsnorm,
        mlp_type=:swiglu,
        tie_embeddings=true,
    )
    @test LifeAI._hf_generation_limits(model, 2, 7) === nothing
    @test_throws ArgumentError LifeAI._hf_generation_limits(model, 2, 8)
    overflow_failure = try
        LifeAI._hf_generation_limits(model, 2, typemax(Int))
        nothing
    catch error
        error
    end
    @test overflow_failure isa ArgumentError
    @test sprint(showerror, overflow_failure) ==
        "ArgumentError: prompt plus generated context exceeds the host integer range"
end

@testset "Qwen3 long-position rotate-half RoPE" begin
    fixture_dir = joinpath(@__DIR__, "fixtures", "qwen3_rope_long_context")
    reference = JSON3.read(read(joinpath(fixture_dir, "reference.json"), String))
    tensors = load_safetensors(joinpath(fixture_dir, "reference.safetensors"))
    positions = Int.(reference["positions_0_based"])
    head_dim = Int(reference["head_dim"])
    rope = RoPE(
        head_dim;
        max_seq_len=Int(reference["max_position_embeddings"]),
        theta=Float64(reference["rope_theta"]),
        style=:rotate_half,
    )
    input = tensors["input"]
    expected_cos = tensors["cos"]
    expected_sin = tensors["sin"]
    expected_rotated = tensors["rotated"]

    @test String(reference["revision"]) ==
          "c1899de289a04d12100db370d81485cdf75e47ca"
    @test String(reference["transformers_version"]) == "4.51.0"
    @test String(reference["rope_style"]) == "rotate_half"
    @test positions == [0, 2_048, 32_767, 40_959]
    @test size(input) == (length(positions), head_dim)

    for (column, position) in enumerate(positions)
        actual = apply_rope(
            reshape(input[column, :], head_dim, 1, 1, 1),
            rope;
            start_pos=position + 1,
        )
        @test vec(actual) ≈ expected_rotated[column, :] atol = 2.0f-5 rtol = 2.0f-5
        @test rope.cos_cache[:, position + 1] ≈
              expected_cos[column, 1:(head_dim ÷ 2)] atol = 2.0f-5 rtol = 2.0f-5
        @test rope.sin_cache[:, position + 1] ≈
              expected_sin[column, 1:(head_dim ÷ 2)] atol = 2.0f-5 rtol = 2.0f-5
        @test sum(abs2, actual) ≈
              sum(abs2, input[column, :]) atol = 1.0f-5 rtol = 1.0f-6
    end

    formula_input = reshape(Float32.(range(-1, 1; length=head_dim)), head_dim, 1, 1, 1)
    for start_pos in (1, 2_049, 32_768, 40_960)
        actual = apply_rope(formula_input, rope; start_pos)
        expected = similar(formula_input)
        position = Float32(start_pos - 1)
        for pair in 1:(head_dim ÷ 2)
            angle = position * rope.inv_freq[pair]
            first = formula_input[pair, 1, 1, 1]
            second = formula_input[pair + head_dim ÷ 2, 1, 1, 1]
            expected[pair, 1, 1, 1] = first * cos(angle) - second * sin(angle)
            expected[pair + head_dim ÷ 2, 1, 1, 1] =
                first * sin(angle) + second * cos(angle)
        end
        @test actual ≈ expected atol = 1.0f-6 rtol = 1.0f-6
        @test sum(abs2, actual) ≈
              sum(abs2, formula_input) atol = 1.0f-5 rtol = 1.0f-6
    end
    @test_throws AssertionError apply_rope(formula_input, rope; start_pos=40_961)
end

@testset "sampled Qwen3 cache matrix with frozen uniforms" begin
    mktempdir() do directory
        tokenizer = load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
        model = GPTModel(
            vocab_size(tokenizer),
            8,
            2,
            1;
            max_seq_len=8,
            use_rope=true,
            norm_type=:rmsnorm,
            mlp_type=:swiglu,
            tie_embeddings=true,
        )
        parameters, states = Lux.setup(Xoshiro(909), model)
        bundle = (; model, parameters, states, tokenizer)
        uniforms = Float32[0.15, 0.85, 0.4]
        results = Dict(
            mode => generate_hf_text(
                bundle,
                "hi";
                cache=mode,
                max_new_tokens=3,
                strategy=:config,
                sample_uniforms=uniforms,
                stop_token_ids=Int[],
                capture_distribution=true,
            ) for mode in (:full, :dynamic, :static)
        )

        @test all(t -> !hasproperty(t, :min_p), results[:full].trace)
        for mode in (:full, :dynamic, :static)
            filtered = generate_hf_text(bundle, "hi"; cache=mode, max_new_tokens=3,
                strategy=:config, min_p=1, sample_uniforms=uniforms, stop_token_ids=Int[],
                capture_distribution=true, top_logprobs=1)
            @test all(t -> t.min_p === 1f0 && t.candidate_count == 1, filtered.trace)
            @test all(t -> only(t.top_logprobs).token_id == t.token_id, filtered.trace)
            @test all(t -> only(t.distribution.probabilities) == 1, filtered.trace)
        end
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; strategy=:greedy, min_p=0)
        for invalid in ((; min_p=1e-100), (; top_p=1e-100), (; temperature=1e100))
            @test_throws ArgumentError generate_hf_text(bundle, "hi"; strategy=:sample,
                max_new_tokens=0, invalid...)
        end

        opts = (; max_new_tokens=3, sample_uniforms=uniforms, stop_token_ids=Int[],
                  strategy=:config, capture_distribution=true)
        zeroed = generate_hf_text(bundle, "hi"; opts..., cache=:full,
            presence_penalty=0.0, frequency_penalty=-0.0)
        @test zeroed.trace == results[:full].trace
        for mode in (:full, :dynamic, :static)
            penalized = generate_hf_text(bundle, "hi"; opts..., cache=mode,
                presence_penalty=0.25, frequency_penalty=0.5, penalize_prompt=false,
                capture_logits=true)
            history = Int[]
            for t in penalized.trace
                expected = copy(t.logits)
                for id in unique(history)
                    expected[id] -= 0.25f0 + 0.5f0 * count(==(id), history)
                end
                @test t.top_logit == maximum(expected)
                @test t.penalized_count == length(unique(history))
                @test t.distribution.logits == expected[t.distribution.token_ids] ./ t.temperature
                push!(history, t.token_id)
            end
        end
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; max_new_tokens=0,
            presence_penalty=-3)
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; max_new_tokens=0,
            frequency_penalty=true)

        for mode in (:full, :dynamic, :static)
            seen = Int[]
            allowed = [2]
            function observe(id)
                push!(seen, id)
                allowed[1] = 3
                return nothing
            end
            forced = generate_hf_text(bundle, "hi"; cache=mode, max_new_tokens=3,
                strategy=:config, sample_uniforms=uniforms, allowed_token_ids=allowed,
                stop_token_ids=Int[], capture_distribution=true, on_token=observe)
            @test seen == forced.generated_ids == fill(2, 3)
            @test all(t -> t.distribution.token_ids == [2] && t.sampled_probability == 1,
                      forced.trace)
            eos = first(tokenizer.eos_ids)
            stopped = generate_hf_text(bundle, "hi"; cache=mode, max_new_tokens=3,
                strategy=:greedy, allowed_token_ids=(eos,))
            @test stopped.generated_ids == [eos]
            @test only(stopped.trace).second_token_id == eos
        end
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; max_new_tokens=0,
                                                     allowed_token_ids=Int[])
        @test_throws ArgumentError generate_hf_text(bundle, "hi"; max_new_tokens=0,
                                                     logit_bias=Dict(0 => 1))

        @test results[:full].strategy === :sample
        @test results[:full].generated_ids == results[:dynamic].generated_ids ==
              results[:static].generated_ids
        @test [step.sample_uniform for step in results[:dynamic].trace] == uniforms
        @test all(step -> step.top_k == 20, results[:dynamic].trace)
        @test all(step -> step.top_p == 0.95f0, results[:dynamic].trace)
        @test all(step -> step.candidate_count <= 20, results[:dynamic].trace)
        @test all(step -> step.distribution !== nothing, results[:dynamic].trace)
        @test all(
            step -> isapprox(sum(step.distribution.probabilities), 1.0f0; atol=1.0f-6),
            results[:dynamic].trace,
        )

        @test_throws ArgumentError generate_hf_text(
            bundle,
            "hi";
            strategy=:sample,
            max_new_tokens=2,
            sample_uniforms=[0.5],
        )
        @test_throws ArgumentError generate_hf_text(
            bundle,
            "hi";
            strategy=:sample,
            max_new_tokens=1,
            sample_uniforms=[NaN],
        )
        @test_throws ArgumentError generate_hf_text(
            bundle,
            "hi";
            strategy=:sample,
            max_new_tokens=1,
            sample_uniforms=[false],
        )
        @test_throws ArgumentError generate_hf_text(
            bundle,
            "hi";
            strategy=:greedy,
            temperature=0.6,
        )
    end
end

@testset "Presence and frequency share the repetition window" begin
    policy = LifeAI._hf_repetition_policy(2, 3, true;
        presence_penalty=0.5, frequency_penalty=0.25)
    history = LifeAI._hf_repetition_history(policy, [4, 1, 1, 2])
    raw = Float32[4, -2, 1.5, 0]
    # Last three IDs are 1, 1, 2. Multiply or divide once, then subtract
    # 0.5 for presence and 0.25 per occurrence.
    @test LifeAI._hf_repetition_scores(raw, history) == Float32[1, -4.75, 1.5, 0]
    logits = reshape(raw, :, 1, 1)
    token, step = LifeAI._hf_greedy_choice(logits, identity, true; repetition=history,
                                            top_logprobs=1)
    @test token == 3
    @test step.penalized_count == 2
    @test step.presence_penalty === 0.5f0
    @test step.frequency_penalty === 0.25f0
    @test only(step.top_logprobs).token_id == 1
    @test step.logits == raw
    @test LifeAI._hf_repetition_scores(raw, history) == Float32[1.25, -4.75, 0, 0]
    LifeAI._hf_remember!(history, 2)
    @test LifeAI._hf_repetition_scores(raw, history) == Float32[4, -5, 0, 0]
    @test raw == Float32[4, -2, 1.5, 0]

    reward = LifeAI._hf_repetition_policy(1, nothing, false;
        presence_penalty=-2, frequency_penalty=-0.5)
    history = LifeAI._hf_repetition_history(reward, [2, 2, 2])
    @test LifeAI._hf_repetition_scores(raw, history) === raw
    for _ in 1:2
        LifeAI._hf_remember!(history, 3)
    end
    token, sampled = LifeAI._hf_sample_choice(logits, identity, Xoshiro(196);
        repetition=history, temperature=0.5, top_k=4, top_p=1, min_p=0.5,
        sample_uniform=0, capture_distribution=true, capture_logits=true)
    @test token == 3
    @test sampled.distribution.logits == Float32[9]
    @test sampled.logits == raw
    @test sampled.penalized_count == 1
    for invalid in (true, nothing, NaN, Inf, "0", nextfloat(2.0), prevfloat(-2.0),
                    1e-80, -1e-80)
        @test_throws ArgumentError LifeAI._hf_repetition_policy(1, nothing, true;
            presence_penalty=invalid)
        @test_throws ArgumentError LifeAI._hf_repetition_policy(1, nothing, true;
            frequency_penalty=invalid)
    end
end

@testset "Sampling workspace reuses storage without aliasing captured steps" begin
    rng = Xoshiro(196)
    workspace = LifeAI._SamplingWorkspace()
    choose(x, opts; work=nothing) = LifeAI._hf_sample_choice(reshape(x, :, 1, 1),
        identity, rng; opts..., workspace=work, capture_logits=true,
        capture_distribution=true, top_logprobs=3, sample_uniform=prevfloat(0.5))
    first_step = choose(Float32[1, 3, 2], (; temperature=1, top_k=3, top_p=1);
                        work=workspace)
    snapshot = deepcopy(first_step)
    for x in (randn(rng, Float32, 32768), Float32[10, 10, 9, -1],
              Float32[-0.0, 0, 0, -0.0, -1], randn(rng, Float16, 257)),
        (t, k, p, m) in ((0.8f0, 40, 0.9, 0.1), (1f0, 1, 0.5, 0),
                         (1f0, length(x), 0.95, 0), (1f-38, 3, 0.8, 0.3))
        opts = (; temperature=t, top_k=k, top_p=p, min_p=m)
        @test isequal(choose(x, opts; work=workspace), choose(x, opts))
        @test isequal(first_step, snapshot)
    end
    logits = randn(rng, Float32, 32768, 1, 1)
    draw() = LifeAI._hf_sample_choice(logits, identity, rng; workspace,
        temperature=0.8f0, top_k=40, top_p=0.9f0, min_p=0.1f0, sample_uniform=0.25)
    draw()
    @test (@allocated draw()) < sizeof(logits)
end

@testset "Qwen3 constrained selection and score adjustments" begin
    raw = Float32[8, 4, 0, 2, 0, 4]
    logits = reshape(raw, :, 1, 1)
    allowed = [6, 2, 4, 2]
    bias = Dict(4 => 2, 1 => 100)
    token_policy = LifeAI._hf_token_policy(6; allowed_token_ids=allowed, logit_bias=bias)
    empty!(allowed)
    empty!(bias)
    token, greedy = LifeAI._hf_greedy_choice(logits, identity, true; token_policy,
                                              top_logprobs=1)
    @test token == 2
    @test greedy.second_token_id == 4
    @test greedy.margin == 0
    @test only(greedy.top_logprobs).token_id == 1
    @test greedy.logits == raw
    token, step = LifeAI._hf_sample_choice(logits, identity, Xoshiro(197); token_policy,
        temperature=1, top_k=2, top_p=1, sample_uniform=0.5, top_logprobs=1,
        capture_distribution=true)
    @test token == 4
    @test step.hf_token_id == 3
    @test step.distribution.token_ids == [2, 4]
    @test step.distribution.hf_token_ids == [1, 3]
    @test step.sampled_probability == 0.5
    @test step.model_logprob ≈ greedy.model_logprob - 2
    policy = LifeAI._hf_repetition_policy(2, nothing, true)
    history = LifeAI._hf_repetition_history(policy, [2, 4, 6])
    # Divide scores by two before adding bias. Repetition acts on original IDs.
    token, adjusted = LifeAI._hf_greedy_choice(logits, identity, false;
                                                token_policy, repetition=history)
    @test token == 4
    @test adjusted.top_logit == 3
    boost = LifeAI._hf_token_policy(6; logit_bias=Dict(6 => 5))
    @test first(LifeAI._hf_greedy_choice(logits, identity, false; token_policy=boost)) == 6
    @test raw == Float32[8, 4, 0, 2, 0, 4]
    @test !LifeAI._hf_token_controls_enabled(LifeAI._hf_token_policy(6; logit_bias=Dict(2 => 0)))
    for ids in (Int[], [0], [7], [true], [2.0], (big(2)^65,), "2", Set([2]))
        @test_throws ArgumentError LifeAI._hf_token_policy(6; allowed_token_ids=ids)
    end
    for b in (Dict(1 => Inf), Dict(0 => 0), Dict(true => 1), Dict(2 => true),
              Dict(1 => NaN), Dict(1 => -101), Dict(2 => 1e-60), [1 => 3])
        @test_throws ArgumentError LifeAI._hf_token_policy(6; logit_bias=b)
    end
    @test history.counts == Dict(2 => 1, 4 => 2, 6 => 1)
    close = reshape([1.0, nextfloat(1.0), -10.0], :, 1, 1)
    for ids in (nothing, [1, 2], [1, 2, 3])
        adjusted = LifeAI._hf_token_policy(3; allowed_token_ids=ids, logit_bias=Dict(3 => 1))
        @test first(LifeAI._hf_greedy_choice(close, identity, false; token_policy=adjusted)) == 2
    end
    raw[1] = NaN
    @test_throws ArgumentError LifeAI._hf_greedy_choice(logits, identity, false; token_policy)
end

@testset "BF16 ranking and trace preserve small score differences" begin
    # Every finite bit pattern, ordered from the most negative to +floatmax.
    patterns = [0xff7f:-1:0x8000; 0x0000:0x7f7f]
    bits_in_order = UInt16.(patterns)
    keys = [LifeAI._hf_bf16_order(bits_in_order, i) for i in eachindex(bits_in_order)]
    @test length(keys) == 65_280 && all(i -> keys[i - 1] < keys[i], 2:length(keys))
    # Construct from storage so reading the fixture cannot flush subnormals.
    for bits in (UInt16[0, 0, 1], UInt16[0x3f80, 0x3b00, 0xbf80], UInt16[0x8001, 0x8000, 0])
        raw = reinterpret(Float32, UInt32.(bits) .<< 16)
        logits = reshape(reinterpret(LifeAI.BFloat16, bits), :, 1, 1)
        order = sortperm(raw; rev=true)
        first_id, second = order[1:2]
        for ids in (nothing, (3, 1, 2))
            token_policy = LifeAI._hf_token_policy(3; allowed_token_ids=ids)
            token, greedy = LifeAI._hf_greedy_choice(logits, identity, true; token_policy)
            @test token == first_id
            _, sampled = LifeAI._hf_sample_choice(logits, identity, Xoshiro(197);
                token_policy, temperature=1, top_k=3, top_p=1, capture_logits=true)
            for t in (greedy, sampled)
                @test isequal(t.logits, raw)
                @test t.second_token_id == second
                @test isequal(t.top_logit, raw[first_id])
                @test isequal(t.second_logit, raw[second])
                @test t.margin == raw[first_id] - raw[second]
            end
        end
    end
end

@testset "Float16 sampling widens before measuring margins" begin
    logits = reshape(Float16[60000, -60000], :, 1, 1)
    for ids in (nothing, [2, 1])
        token_policy = LifeAI._hf_token_policy(2; allowed_token_ids=ids)
        _, step = LifeAI._hf_sample_choice(logits, identity, Xoshiro(197);
            token_policy, temperature=1, top_k=2, top_p=1)
        @test step.margin == step.top_logit - step.second_logit == 120000f0
    end
end

@testset "Only internal batch overrides reuse a sequence trie" begin
    policy = LifeAI._hf_token_policy(5; allowed_token_sequences=[(2, 3), (2, 5)])
    trie = policy.allowed_token_sequences
    inherited = LifeAI._hf_token_policy(5, trie; logit_bias=Dict(3 => 1))
    @test inherited.allowed_token_sequences === trie
    @test_throws ArgumentError LifeAI._hf_token_policy(5; allowed_token_sequences=trie)
    @test_throws ArgumentError LifeAI._hf_token_policy(5, trie; allowed_token_ids=[3])
end
