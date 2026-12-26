# CPU attention for one decode step with a fixed-capacity cache. No weights.
# Compare against the previous implementation with
#   git show 9f79f0e:src/generation/xla_kv_cache.jl > /tmp/xla_kv_cache_200.jl
#   OPENBLAS_NUM_THREADS=1 julia --project=. benchmarks/static_kv_prefix.jl /tmp/xla_kv_cache_200.jl
using LifeAI
using Random: Xoshiro
using Statistics: median

module StaticPrefixBaseline
    using LifeAI: GPTModel, MultiHeadAttention, TransformerBlock, Tokenizer, _strict_host_int
end

function prefix_trial(f)
    result = @timed f()
    return (result.bytes, result.time)
end

function prefix_summary(trials)
    return (; bytes=Int(median(first.(trials))),
            median_us=round(1e6 * median(last.(trials)); digits=2))
end

function benchmark_static_prefix()
    compare = isdefined(StaticPrefixBaseline, :_scaled_dot_product_attention_valid_prefix)
    rng = Xoshiro(201)
    capacity = 4096
    q = randn(rng, Float32, 64, 8, 1, 1)
    k = randn(rng, Float32, 64, 2, capacity, 1)
    v = randn(rng, Float32, size(k))
    println((; julia=VERSION, cpu=Sys.CPU_NAME, q=size(q), kv=size(k), dtype=eltype(q)))
    for n in (64, 512, capacity)
        current() = LifeAI._scaled_dot_product_attention_valid_prefix(q, k, v, Int32(n))
        previous() = StaticPrefixBaseline._scaled_dot_product_attention_valid_prefix(
            q, k, v, Int32(n))
        result = current()
        expected, _ = LifeAI.batched_scaled_dot_product_attention(
            q, k[:, :, 1:n, :], v[:, :, 1:n, :]; is_causal=false)
        @assert result ≈ expected
        compare && @assert isapprox(result, previous(); atol=1f-5, rtol=2f-5)
        GC.gc()
        if !compare
            trials = [prefix_trial(current) for _ in 1:31]
            println((; n, current=prefix_summary(trials)))
            continue
        end
        trials = map(1:31) do i
            if isodd(i)
                (prefix_trial(previous), prefix_trial(current))
            else
                second = prefix_trial(current)
                (prefix_trial(previous), second)
            end
        end
        println((; n, baseline=prefix_summary(first.(trials)),
                 current=prefix_summary(last.(trials))))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || throw(ArgumentError("expected one trusted baseline path or no arguments"))
    isempty(ARGS) || Base.include(StaticPrefixBaseline, abspath(only(ARGS)))
    # Julia 1.12 must see the methods added by the optional include above.
    Base.invokelatest(benchmark_static_prefix)
end
