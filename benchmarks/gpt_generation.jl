# OPENBLAS_NUM_THREADS=1 julia --project=. benchmarks/gpt_generation.jl
# Random CPU model, no external weights. Include all per-request allocations.
using LifeAI: GPTModel, generate, generate_cached
using LinearAlgebra: BLAS
using Lux
using Random: Xoshiro
using Statistics: median

# Forward exactly as a generic three-argument model. The ordinary GPT call
# always projects every position, including after the generation optimization.
struct FullProjection{M}
    model::M
    vocab_size::Int
    max_seq_len::Int
end
(m::FullProjection)(tokens, ps, st) = m.model(tokens, ps, st)

function compare_generation(left, right, options, repeats)
    @assert left() == right()
    GC.gc()
    function measure(f)
        sample = @timed f()
        return (; sample.time, sample.bytes)
    end
    trials = map(1:repeats) do i
        if isodd(i)
            (measure(left), measure(right))
        else
            b = measure(right)
            (measure(left), b)
        end
    end
    summary(rows) = (; median_ms=round(1e3 * median(t.time for t in rows); digits=3),
                       median_bytes=Int(median(t.bytes for t in rows)))
    println((; options..., before=summary(first.(trials)), after=summary(last.(trials))))
    flush(stdout)
end

function benchmark_gpt_generation(; repeats=9)
    model = GPTModel(16_384, 64, 4, 2; max_seq_len=512, num_kv_heads=2,
                     tie_embeddings=true, norm_type=:rmsnorm, mlp_type=:swiglu)
    rng = Xoshiro(91)
    ps, st = Lux.setup(rng, model)
    prompt = rand(rng, 1:model.vocab_size, 96)
    full = FullProjection(model, model.vocab_size, model.max_seq_len)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, threads=BLAS.get_num_threads(),
             vocab=model.vocab_size, prompt=length(prompt), window=model.max_seq_len, repeats))
    flush(stdout)
    eager(m) = generate(m, ps, st, prompt; temperature=0, max_new_tokens=8)
    compare_generation(() -> eager(full), () -> eager(model),
        (; comparison=:full_vs_last_projection, generated=8), repeats)
    cached(cache) = generate_cached(model, ps, st, prompt; cache, temperature=0, max_new_tokens=64)
    compare_generation(() -> cached(:dynamic), () -> cached(:static),
        (; comparison=:dynamic_vs_static, generated=64), repeats)
end

benchmark_gpt_generation()
