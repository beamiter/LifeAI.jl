using Test
using BFloat16s: BFloat16
using Random: Xoshiro
using NNlib: softmax

if isdefined(@__MODULE__, :LifeAI)
    using .LifeAI:
        MAX_SAMPLING_VOCAB_SIZE,
        _validate_device_sampling_options,
        _validate_device_sampling_uniform,
        device_sample_token,
        _sample_categorical,
        _sample_token,
        _sampling_request,
        _SamplingWorkspace,
        _sampling_distribution
else
    include(joinpath(@__DIR__, "..", "src", "generation", "sampling.jl"))
    include(joinpath(@__DIR__, "..", "src", "generation", "xla_sampling.jl"))
end

@testset "sampling temperature overflow fallback" begin
    for logits in (Float32[10, 9, 8], Float32[-8, -9, -10],
                   Float32[floatmax(Float32), 0, -floatmax(Float32)])
        scores, probabilities = _sampling_distribution(logits;
            temperature=nextfloat(0.0f0))
        @test all(isfinite, scores)
        @test probabilities == [1.0, 0.0, 0.0]
        @test _sample_categorical(probabilities, prevfloat(1.0)) == 1
    end
    for logits in (Float32[10, 10, 9], Float32[-9, -9, -10],
                   fill(floatmax(Float32), 3))
        scores, probabilities = _sampling_distribution(logits; temperature=1f-38)
        @test all(isfinite, scores)
        expected = logits[1] == logits[3] ? fill(1 / 3, 3) : [0.5, 0.5, 0.0]
        @test probabilities ≈ expected
        filtered, kept = _sampling_distribution(logits;
            temperature=1f-38, top_k=1, top_p=0.5)
        @test findall(isfinite, filtered) == [1]
        @test kept == [1, 0, 0]
    end
    # Ordinary inputs still return the original, uncentered Float32 scores and
    # use exactly the existing Float32 softmax path.
    logits = Float32[4, 3, 2, 1]
    scores, probabilities = _sampling_distribution(logits; temperature=0.7f0)
    @test eltype(scores) === Float32
    @test scores == logits ./ 0.7f0
    @test probabilities == softmax(logits ./ 0.7f0)
    for logits in (Float32[Inf, 0], Float32[-Inf, 0], Float32[NaN, 0],
                   Float64[floatmax(Float64), 0])
        @test_throws ArgumentError _sampling_distribution(logits; temperature=1f-38)
    end
end

if isdefined(@__MODULE__, :LifeAI)
    @testset "sampling trace preserves overflow fallback precision" begin
        for (logits, temperature) in ((Float32[10, 10, 9], 1f-38),
                                      (Float32[4, 3, 2], 0.7f0))
            for uniform in (prevfloat(0.5), 0.5, prevfloat(1.0))
                token, trace = LifeAI._hf_sample_choice(
                    reshape(logits, :, 1, 1), identity, Xoshiro(148);
                    temperature, top_k=length(logits), top_p=1.0f0,
                    sample_uniform=uniform, capture_distribution=true,
                )
                scores, probabilities = _sampling_distribution(logits; temperature)
                expected_type = temperature == 0.7f0 ? Float32 : Float64
                @test eltype(trace.distribution.logits) === expected_type
                @test eltype(trace.distribution.probabilities) === expected_type
                @test all(isfinite, trace.distribution.logits)
                @test trace.distribution.logits == scores
                @test trace.distribution.probabilities == probabilities
                @test token == _sample_categorical(probabilities, uniform)
                @test trace.sampled_probability === probabilities[token]
                @test trace.candidate_count == length(scores)
            end
        end
    end
end

struct OversizedSamplingVector <: AbstractVector{Float32} end
Base.size(::OversizedSamplingVector) = (MAX_SAMPLING_VOCAB_SIZE + 1,)
Base.getindex(::OversizedSamplingVector, ::Int) = 0.0f0

@testset "sampling validation and deterministic filters" begin
    logits = Float32[4, 3, 2, 1]
    @test_throws ArgumentError _sampling_distribution(logits; top_k=true)
    @test_throws ArgumentError _sampling_distribution(logits; top_p=true)
    @test_throws ArgumentError _sampling_distribution(logits; top_p=big"1e-1000")
    @test_throws ArgumentError _sampling_distribution(logits; temperature=true)
    @test_throws ArgumentError _sampling_distribution(logits; top_k=big(typemax(Int)) + 1)
    @test_throws ArgumentError _sampling_distribution(logits; temperature=1.0e-100)
    @test_throws ArgumentError _sampling_distribution(BigFloat[big"1e10000", 0])
    @test_throws ArgumentError _sampling_distribution(OversizedSamplingVector())
    @test_throws ArgumentError _sample_categorical(OversizedSamplingVector(), 0.5)
    @test_throws ArgumentError _sample_categorical(Float32[0.5, 0.5], false)
    @test_throws ArgumentError _sample_categorical(Float32[0.5, 0.5], true)
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=true, top_k=2, top_p=1,
    )
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=1, top_k=true, top_p=1,
    )
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=1, top_k=big(typemax(Int)) + 1, top_p=1,
    )
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=1, top_k=2, top_p=true,
    )
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=big"1e-1000", top_k=2, top_p=1,
    )
    @test_throws ArgumentError _validate_device_sampling_options(;
        temperature=1, top_k=2, top_p=big"1e-1000",
    )
    @test_throws ArgumentError _validate_device_sampling_uniform(false)
    @test_throws ArgumentError _validate_device_sampling_uniform(prevfloat(1.0))
    @test_throws ArgumentError device_sample_token(
        BigFloat[big"1e1000", 0], 0.5; temperature=1, top_k=2, top_p=1,
    )
    @test_throws ArgumentError device_sample_token(
        OversizedSamplingVector(), 0.5; temperature=1, top_k=2, top_p=1,
    )

    tied, _ = _sampling_distribution(Float32[2, 1, 1, 0]; top_k=2, top_p=1)
    @test findall(isfinite, tied) == [1, 2]
    top_k_only, top_k_probabilities = _sampling_distribution(logits; top_k=2, top_p=1)
    @test findall(isfinite, top_k_only) == [1, 2]
    @test top_k_probabilities[3:4] == zeros(Float32, 2)

    for p in (1, 1.0f0, 1.0)
        tail_scores, tail_probabilities = _sampling_distribution(Float32[0, -20]; top_p=p)
        @test all(isfinite, tail_scores)
        @test all(>(0), tail_probabilities)
        @test tail_scores == Float32[0, -20]
        limited, limited_probabilities = _sampling_distribution(Float32[0, -20]; top_k=1, top_p=p)
        @test findall(isfinite, limited) == [1]
        @test limited_probabilities == Float32[1, 0]
    end
    for invalid in (true, 0, -1, Inf, NaN, 1.01)
        @test_throws ArgumentError _sampling_distribution(Float32[0, -20]; top_p=invalid)
    end

    nucleus_logits = log.(Float32[0.4, 0.3, 0.2, 0.1])
    filtered, probabilities = _sampling_distribution(nucleus_logits; top_p=0.6)
    @test findall(isfinite, filtered) == [1, 2]
    @test probabilities ≈ Float32[4 / 7, 3 / 7, 0, 0] atol=1.0f-6

    smallest, _ = _sampling_distribution(nucleus_logits; top_p=0.4)
    @test findall(isfinite, smallest) == [1]

    stable_tie, _ = _sampling_distribution(log.(Float32[0.4, 0.3, 0.3]); top_p=0.6)
    @test findall(isfinite, stable_tie) == [1, 2]

    tied_logits = Float32[4, 1, 4, 0]
    @test _sample_token(
        tied_logits, Xoshiro(1); top_k=4, top_p=0.4, sample_uniform=0.5,
    ) == 1
    @test device_sample_token(
        tied_logits, 0.5; temperature=1, top_k=4, top_p=0.4,
    ) == 1
    tie_at_k = Float32[3, 3, 3, -20]
    for uniform in 0.0f0:0.05f0:0.95f0
        @test device_sample_token(
            tie_at_k, uniform; temperature=1, top_k=2, top_p=1,
        ) == _sample_token(
            tie_at_k, Xoshiro(2); top_k=2, top_p=1, sample_uniform=uniform,
        )
    end
    @test device_sample_token(
        Float32[0, 0], 0.5; temperature=1, top_k=2, top_p=1,
    ) == _sample_token(
        Float32[0, 0], Xoshiro(3); top_k=2, top_p=1, sample_uniform=0.5,
    ) == 2

    rng = Xoshiro(12)
    @test _sample_token(Float32[3, 3, 1], rng; top_k=1, sample_uniform=0.5) == 1
end

@testset "sampling matches dense nucleus ranking at Float32 cutoffs" begin
    # Reference the full vocabulary at every stage, including the -Inf tail.
    # Numeric comparison breaks top-k ties (including signed zeros) by index.
    rng = Xoshiro(257)
    workspace = _SamplingWorkspace()
    for (logits, temperature, k) in (
        (randn(rng, Float32, 4097), 0.8f0, 40),
        (randn(rng, Float32, 1025), 0.6f0, 257),
        (rand(rng, -2:2, 513), 0.8f0, 513),
        (rand(rng, -3:3, 513), 1f0, 128),
        (Float32[-0.0, 0, -0.0, 0, -1], 1f0, 3),
        (Float32[3, 3, 2, 1], 0.7f0, 1),
        (Float32[3, 3, 2, 1], 0.7f0, 8),
        (Float32[10, 10, 9, 10, 8], 1f-38, 4),
        # Sparse top-k with distinct scores, signed ties and widened scores.
        (randn(rng, Float32, 32_768), 0.8f0, 40),
        (repeat(Float32[-0.0, 0, -1, 0], 512), 1f0, 15),
        (repeat(Float32[10, 10, 9, 8], 512), 1f-38, 16),
        # Sparse top-k compacts multiple candidate blocks before top-p.
        (randn(rng, Float32, 65_536), 0.8f0, 256),
        (repeat(Float32[-0.0, 0, -1, 0], 16_384), 1f0, 256),
        # Even and odd pairwise CDF splits around the sparse path boundary.
        (randn(rng, Float32, 1031), 0.8f0, 129),
        (randn(rng, Float32, 1032), 0.8f0, 129),
        (randn(rng, Float32, 8195), 0.8f0, 257),
        # At -O0 on Julia 1.12.6, cumsum of just the first 229 entries
        # misses the full CDF at rank 114 (0.6684217 vs 0.6684218).
        (randn(Xoshiro(3), Float32, 12_781), 0.8f0, 229),
        # Off-centre peaks, including a tie across the cutoff.
        (vcat(Float32.(1:4000), zeros(Float32, 96)), 32f0, 16),
        (Float32[8 - abs(i - 2901) for i in 1:4096], 1f0, 16),
        # A flat first half hides the peak and exhausts the candidate budget.
        (vcat(zeros(Float32, 2250), Float32.(1:1750), zeros(Float32, 96)), 32f0, 16),
    )
        original = copy(logits)
        scores, _ = _sampling_distribution(logits; temperature)
        order = sortperm(scores; lt=(>), alg=Base.Sort.MergeSort)
        scores[order[(k + 1):end]] .= -Inf
        ranked = sortperm(scores; rev=true, alg=Base.Sort.MergeSort)
        cumulative = cumsum(softmax(scores[ranked]))
        boundary = Float32(cumulative[max(1, min(k, length(scores)) ÷ 2)])
        for p in (prevfloat(boundary), boundary, nextfloat(boundary), 0.9f0, 1f0)
            0 < p <= 1 || continue
            expected = copy(scores)
            if p < 1
                cutoff = something(findfirst(>=(p), cumulative), length(scores))
                expected[ranked[(cutoff + 1):end]] .= -Inf
            end
            actual, probs = _sampling_distribution(logits; temperature, top_k=k, top_p=p)
            @test isequal(actual, expected)
            @test isequal(probs, softmax(expected))
            reuse = _sampling_distribution(logits; temperature, top_k=k, top_p=p, workspace)
            @test isequal(reuse, (actual, probs))
        end
        @test isequal(logits, original)
    end
end

@testset "sparse top-k without nucleus preserves scores and tail mass" begin
    rng = Xoshiro(368)
    workspace = _SamplingWorkspace()
    input = randn(rng, Float32, 8192)
    input[2:2:end] .= NaN # outside the strided host view
    for logits in (view(input, 1:2:8192), repeat(Float32[-0.0, 0, -1, -2], 512),
                   vcat(0f0, fill(-20f0, 1024))), k in (1, 40, 128), ratio in (0f0, 0.5f0, 1f0)
        expected = collect(logits)
        order = sortperm(expected; lt=(>), alg=Base.Sort.MergeSort)
        expected[order[(k + 1):end]] .= -Inf
        peak = Float64(maximum(expected))
        expected[exp.(Float64.(expected) .- peak) .< ratio] .= -Inf
        for p in (nothing, 1.0)
            scores, probs = _sampling_distribution(logits; top_k=k, top_p=p, min_p=ratio, workspace)
            @test isequal(scores, expected)
            @test isequal(probs, softmax(expected))
        end
    end
    for bad in (Inf32, -Inf32, NaN32)
        input[8191] = bad
        @test_throws ArgumentError _sampling_distribution(view(input, 1:2:8192);
            temperature=nextfloat(0f0), top_k=1, workspace)
    end
end

@testset "Top-k cutoffs preserve ties across batching and selection boundaries" begin
    rng = Xoshiro(730)
    workspace = _SamplingWorkspace()
    for (n, k) in ((3199, 40), (3200, 40), (3201, 40), (4096, 40),
                   (4096, 256), (8192, 64), (8192, 65), (18_810, 40), (18_812, 40),
                   (18_814, 40), (32_768, 256))
        # A late rising block hides the peak from the initial window and
        # uses up the candidate budget. At the three sizes near 18,812
        # the compacted pool has 8191, 8192 and 8193 entries respectively.
        rising = zeros(Float32, n)
        for i in (n ÷ 2 + k + 1):(n - k)
            rising[i] = n - (n - k - i) ÷ 3
        end
        ties = rand(rng, Float32[-1, -0.0, 0, -0.0], n)
        for logits in (rising, ties, randn(rng, Float32, n))
            original = copy(logits)
            order = sortperm(logits; lt=(>), alg=Base.Sort.MergeSort)
            expected = copy(logits)
            expected[order[k+1:end]] .= -Inf
            scores, _ = _sampling_distribution(logits; top_k=k, workspace)
            @test isequal(scores, expected)
            @test isequal(logits, original)
        end
    end
end

@testset "Float32 bucket cutoffs preserve exact ties and signs" begin
    rng = Xoshiro(751)
    workspace = _SamplingWorkspace()
    for (n, k) in ((4095, 256), (4096, 256), (4097, 256),
                   (4096, 512), (4096, 513), (32_768, 256))
        # The kth zero in bit order is negative, but both zero signs must
        # tie in input order. Include the nearest positive and negative values.
        signed = fill(-0f0, n)
        signed[end-63:end] .= 0f0
        signed[1] = nextfloat(0f0)
        signed[2] = prevfloat(0f0)
        # All these scores have the same twelve leading bits.
        packed = 1f0 .+ rand(rng, 0:255, n) .* eps(Float32)
        # One visible outlier keeps the large, nonuniform bucket in play.
        outlier = copy(packed)
        outlier[end] = 2f0
        for logits in (signed, packed, outlier, fill(-1f0, n), -abs.(randn(rng, Float32, n)))
            original = copy(logits)
            order = sortperm(logits; lt=(>), alg=Base.Sort.MergeSort)
            expected = copy(logits)
            expected[order[k+1:end]] .= -Inf
            scores, _ = _sampling_distribution(logits; top_k=k, workspace)
            @test isequal(scores, expected)
            @test isequal(logits, original)
        end
    end
end

@testset "Suppressed stop tokens have zero mass before all sampling filters" begin
    rng, reference = Xoshiro(182), Xoshiro(182)
    # Masked logits are still model outputs. Nonfinite scores are errors,
    # never an excuse to fall back to a suppressed token or draw again.
    for temperature in (0, 0.8)
        request = _sampling_request(temperature, 1, 0.5, 1)
        for scores in (Float32[10, -Inf, -Inf], Float32[NaN, 1, 2])
            @test_throws ArgumentError _sample_token(scores, rng, request, nothing, (1,))
        end
    end
    @test rand(rng, UInt64) == rand(reference, UInt64)
    for T in (Float32, Float64)
        # Center the wide-precision fallback at the allowed peak. Otherwise
        # the distant masked maximum would round scores 2 and 3 to a tie.
        scores = T[floatmax(Float32), 1, 2]
        request = _sampling_request(nextfloat(0f0), 1, 0.5, 1)
        @test _sample_token(scores, rng, request, 0f0, (1,)) == 3
        @test _sample_token(scores, rng, request, 0f0) == 1
    end
    # These two distinct logits tie after scaling in Float32. A suppressed
    # extreme must not force eligible logits into the wider precision path.
    a = nextfloat(1.5f0, 6)
    b = nextfloat(a)
    for reuse in (true, false), T in (Float32, Float64)
        request = _sampling_request(0.3f0, 1, nothing, nothing; reuse)
        @test _sample_token(T[a, b], rng, request, 0f0) == 1
        for c in (0f0, floatmax(Float32), -floatmax(Float32))
            @test _sample_token(T[c, a, b], rng, request, 0f0, (1,)) == 2
        end
    end
    # A finite but unrepresentable source value is still invalid, even
    # when the token is suppressed and the rest of the vocabulary is valid.
    request = _sampling_request(0.3f0, 1, nothing, nothing)
    @test_throws ArgumentError _sample_token([floatmax(Float64), a, b], rng, request, 0f0, (1,))
    # More slots than legal tokens, in both dense and sparse sampling.
    logits = zeros(Float32, 4096)
    logits[23] = -10
    stops = Set(setdiff(eachindex(logits), [23]))
    original = copy(logits)
    for k in (1, 8, 256, nothing), p in (0.5, 1.0)
        r = _sampling_request(0.8, k, p, 0.2)
        @test _sample_token(logits, rng, r, prevfloat(1.0), stops) == 23
        @test _sample_token(logits, rng, r, 0.0) == 1
    end
    @test logits == original
end

@testset "Fast host choices preserve greedy order and singleton draws" begin
    rng, reference = Xoshiro(728), Xoshiro(728)
    request = _sampling_request(0.3f0, 1, 0.07, 1)
    uniform = prevfloat(1.0)
    for T in (Float32, Float64)
        raw = repeat(T[-3, 0, -1, 0], 1024)
        logits = view(raw, 1:2:length(raw))
        logits[begin] = logits[end] = 2
        @test _sample_token(logits, rng, nothing) == argmax(logits) == 1
        @test _sample_token(logits, rng, nothing, nothing, (1,)) == length(logits)
        @test _sample_token(logits, rng, request, uniform, (1,)) == length(logits)
        @test _sample_token(T[-0.0, 0, -1], rng, nothing) == argmax(T[-0.0, 0, -1])
        @test _sample_token(T[-0.0, 0, -1], rng, request, uniform) == 1
        @test _sample_token(T[-3, -2, -3], rng, nothing) == 2
        for invalid in (T(Inf), T(-Inf), T(NaN))
            logits[end] = invalid
            @test_throws ArgumentError _sample_token(logits, rng, nothing)
            @test_throws ArgumentError _sample_token(logits, rng, request, nothing, (length(logits),))
        end
    end
    # Greedy uses the original precision, while temperature sampling uses Float32.
    precise = [1.0, nextfloat(1.0)]
    @test _sample_token(precise, rng, nothing) == 2
    @test _sample_token(precise, rng, request, uniform) == 1
    for invalid in (true, NaN, Inf, -eps(), 1.0)
        @test_throws ArgumentError _sample_token(precise, rng, request, invalid)
    end
    @test rand(rng, UInt64) == rand(reference, UInt64)
    for x in (Float32[1], Float32[4, 5, 5], randn(Xoshiro(812), Float32, 32_768))
        _, probs = _sampling_distribution(x; temperature=0.3f0, top_k=1, top_p=0.07, min_p=1)
        @test _sample_token(x, rng, request) == _sample_categorical(reference, probs)
    end
    @test rand(rng, UInt64) == rand(reference, UInt64)
    @test isempty(request.workspace.probabilities)
end

@testset "request-local sampling replays draws with bounded scratch" begin
    logits = randn(Xoshiro(917), Float32, 32_768)
    rng, reference = Xoshiro(109), Xoshiro(109)
    greedy = _sampling_request(0, nothing, nothing, nothing)
    @test _sample_token(logits, rng, greedy) == argmax(logits)
    for p in (0.9f0, 1f0)
        request = _sampling_request(0.8, 40, p, 0.1)
        for values in (logits, Float32[3, 3, 0, -1], reverse(logits))
            _, probs = _sampling_distribution(values; temperature=0.8,
                top_k=40, top_p=p, min_p=0.1)
            @test _sample_token(values, rng, request) ==
                  _sample_categorical(probs, rand(reference, Float32))
            @test _sample_token(values, rng, request, prevfloat(1.0)) ==
                  _sample_categorical(probs, prevfloat(1.0))
        end
        @test rand(rng, UInt64) == rand(reference, UInt64)
        @test (@allocated _sample_token(logits, rng, request, 0.5)) < 16_384
    end
end

@testset "sparse nucleus reuses scratch at vocabulary scale" begin
    logits = randn(Xoshiro(505), Float32, 151_936)
    workspace = _SamplingWorkspace()
    draw(k) = _sampling_distribution(logits; temperature=0.8f0, top_k=k,
        top_p=0.9f0, min_p=0.1f0, workspace)
    for k in (40, 256)
        scores, probs = draw(k)
        @test count(isfinite, scores) <= k
        @test probs == softmax(scores)
        @test (@allocated draw(k)) < 16_384
    end
end

@testset "Sparse requests can alternate ordinary and overflow draws" begin
    logits = randn(Xoshiro(603), Float32, 32_768)
    extreme = copy(logits)
    extreme[1] = extreme[end] = floatmax(Float32)
    a, b = Xoshiro(604), Xoshiro(604)
    for p in (0.95f0, 1f0)
        request = _sampling_request(0.5f0, 40, p, 0.125f0)
        work = request.workspace
        _, expected = _sampling_distribution(logits, request.options, nothing)
        @test _sample_token(logits, a, request) == _sample_categorical(b, expected)
        snapshot = copy(work.probabilities)
        @test _sample_token(extreme, a, request, prevfloat(0.5)) === 1
        @test _sample_token(extreme, a, request, 0.5) === length(logits)
        @test work.probabilities == snapshot == expected
        @test _sample_token(extreme, a, request, nothing, (1,)) === length(logits)
        rand(b, Float32)
        @test _sample_token(logits, a, request) == _sample_categorical(b, expected)
        @test rand(a, UInt64) == rand(b, UInt64)
    end
end

@testset "Filtered draws preserve CDF boundaries and vocabulary IDs" begin
    a, b = Xoshiro(714), Xoshiro(714)
    input = randn(Xoshiro(81), Float32, 4096)
    # Reuse a workspace across sparse and dense draws, including a wide
    # precision fallback. Suppressed and underflowed masses must be skipped.
    for reuse in (true, false), p in (0.93f0, 1f0)
        request = _sampling_request(0.5f0, 40, p, nothing; reuse)
        for logits in (input, input[1:319], input[1:320], input[1:21],
                       repeat(Float32[-0.0, 0, -200], 1024),
                       vcat(floatmax(Float32), input, floatmax(Float32)))
            masked = (2, 7)
            _, probs = _sampling_distribution(logits, request.options, nothing, masked)
            first_mass = first(filter(!iszero, probs))
            boundary = Float64(first_mass) / sum(Float64, probs)
            for u in (0.0, prevfloat(boundary), boundary, nextfloat(boundary), prevfloat(1.0))
                0 <= u < 1 || continue
                id = _sample_token(logits, a, request, u, masked)
                @test id isa Int && id == _sample_categorical(probs, u)
            end
            @test _sample_token(logits, a, request, nothing, masked) == _sample_categorical(b, probs)
        end
        for invalid in (true, NaN, -eps(), 1.0)
            @test_throws ArgumentError _sample_token(input, a, request, invalid)
        end
    end
    @test rand(a, UInt64) == rand(b, UInt64)
end

function _sampling_reference_probabilities(scores)
    raw = softmax(scores)
    total = sum(Float64, raw)
    return isapprox(total, 1.0; atol=32eps(Float32), rtol=32eps(Float32)) ?
        raw : Float32.(raw ./ total)
end

@testset "softmax rounding on long equal tails" begin
    # Julia 1.12.6 at -O0 accumulates 1.000003927 and 0.999995975 for
    # these two inputs. Some optimized reductions already meet tolerance.
    workspace = _SamplingWorkspace()
    for logits in (vcat(1f0, fill(-10f0, 175), -10.5f0),
                   vcat(1f0, Float32(nextfloat(Float16(1))), fill(-10f0, 254), -10.5f0))
        expected = _sampling_reference_probabilities(logits ./ 2f0)
        for work in (nothing, workspace)
            scores, probs = _sampling_distribution(logits; temperature=2,
                top_k=257, top_p=1, min_p=0, workspace=work)
            @test scores == logits ./ 2f0
            @test probs == expected
            @test _sample_categorical(probs, 0.0) == 1
            @test _sample_categorical(probs, prevfloat(1.0)) == length(logits)
            request = _sampling_request(2, 257, 1, 0; reuse=work !== nothing)
            boundary = Float64(first(probs)) / sum(Float64, probs)
            @test _sample_token(logits, Xoshiro(1), request, boundary) ==
                  _sample_categorical(probs, boundary)
        end
    end
    @test_throws ArgumentError _sample_categorical([0.5, 0.50001], 0.5)
    @test_throws ArgumentError _sample_categorical([0.5, 0.49999], 0.5)
end

@testset "top-p resolves signed-zero ties in vocabulary order" begin
    # Equal probabilities make both nucleus boundaries exactly representable.
    # Top-k retains the first k entries. Top-p ranks +0 ahead of -0.
    logits = repeat(Float32[-0.0, 0.0], 16_384)
    workspace = _SamplingWorkspace()
    draw(k, p) = _sampling_distribution(logits; top_k=k, top_p=p, workspace)
    for k in (length(logits), 128, length(logits)), p in (0.375f0, 0.625f0)
        scores, probabilities = draw(k, p)
        keep = Int(k * p)
        ids = sort(vcat(2:2:k, 1:2:k)[1:keep])
        @test findall(isfinite, scores) == ids
        @test isequal(scores[ids], logits[ids])
        @test _sample_categorical(probabilities, 0.0) == first(ids)
        @test _sample_categorical(probabilities, prevfloat(1.0)) == last(ids)
    end
    # A warmed dense draw should not allocate a vocabulary-sized sort buffer.
    @test (@allocated draw(length(logits), 0.625f0)) < sizeof(logits)
end

@testset "sampling buffers preserve token replay and prior distributions" begin
    left, right = Xoshiro(318), Xoshiro(318)
    logits = randn(Xoshiro(52), Float32, 4096)
    saved = _sampling_distribution(logits; top_k=40, top_p=0.9f0)
    snapshot = copy.(saved)
    for (input, k, t) in ((logits, 40, 0.7f0), (reverse(logits), 1, 1f0),
                          (Float32[-2, 4, 4, 1], 1, 1f-38), (Float32[0], 1, 1f0))
        scores, probs = _sampling_distribution(input; temperature=t, top_k=k, top_p=0.8f0)
        @test isequal(probs, softmax(scores))
        @test _sample_token(input, left; temperature=t, top_k=k, top_p=0.8f0) ==
              _sample_categorical(probs, rand(right, Float32))
        @test isequal(saved, snapshot)
    end
    @test rand(left, UInt64) == rand(right, UInt64)
    @test_throws ArgumentError _sample_token(Float32[NaN, 3], left; temperature=0)
    @test_throws ArgumentError _sample_token(Float32[Inf, 3], left; temperature=1, top_k=1)
end

@testset "BF16 host logits preserve Float32 bits and traces" begin
    # Construct the inputs from bits. On LLVM 18 a BF16 broadcast in the
    # fixture itself can fail before any production code is reached.
    patterns = repeat(UInt16[0x0000, 0x8000, 0x0001, 0x8001, 0x3f80, 0xc000, 0x4000], 128)
    raw = collect(reinterpret(BFloat16, patterns))
    expected = reinterpret(Float32, UInt32.(patterns) .<< 16)
    scores, probabilities = _sampling_distribution(view(raw, :))
    @test isequal(scores, expected)
    @test probabilities == _sampling_reference_probabilities(collect(expected))
    work = _SamplingWorkspace()
    @test isequal(_sampling_distribution(view(raw, :); workspace=work), (scores, probabilities))
    if isdefined(@__MODULE__, :LifeAI)
        logits = reshape(raw, :, 1, 1)
        token, trace = LifeAI._hf_greedy_choice(logits, identity, true)
        @test token == 7
        @test trace.second_token_id == 14
        @test isequal(trace.logits, expected)
        _, sampled = LifeAI._hf_sample_choice(
            logits, identity, Xoshiro(826); temperature=1f0, top_k=40, top_p=0.9f0,
            sample_uniform=0.25, capture_logits=true,
        )
        @test isequal(sampled.logits, expected)
    end
end

@testset "min-p uses the peak after temperature, top-k and top-p" begin
    logits = Float32[4, 3, 2, 1]
    for bad in (true, false, "0.5", -eps(), Inf, NaN, nextfloat(1.0), big"1e-1000")
        @test_throws ArgumentError _sampling_distribution(logits; min_p=bad, top_k=1)
    end
    for t in (0.5f0, 1f0, 2f0), k in (1, 3, 4), p in (0.85f0, 1f0)
        opts = (; temperature=t, top_k=k, top_p=p)
        baseline = _sampling_distribution(logits; opts...)
        @test isequal(_sampling_distribution(logits; opts..., min_p=0), baseline)
        for ratio in (0.2f0, 0.4f0, 1f0)
            scores, probs = _sampling_distribution(logits; opts..., min_p=ratio)
            expected = copy(first(baseline))
            ref = softmax(Float64.(expected))
            expected[ref .< ratio * maximum(ref)] .= -Inf
            @test isequal(scores, expected)
            @test isequal(probs, softmax(expected))
        end
    end
    # Before nucleus filtering, dropping the tail would let 0.6 / 0.9
    # cross 0.65 on its own. The second candidate must still survive.
    scores, probs = _sampling_distribution(log.(Float32[6, 3, 1]); top_p=0.65, min_p=0.3)
    @test findall(isfinite, scores) == [1, 2]
    @test probs ≈ [2/3, 1/3, 0]
    for t in (1f0, nextfloat(0f0))
        scores, probs = _sampling_distribution(Float32[10, 9, 10]; temperature=t, min_p=1)
        @test findall(isfinite, scores) == [1, 3]
        @test probs == [0.5, 0, 0.5]
    end
    @test logits == Float32[4, 3, 2, 1]
end
