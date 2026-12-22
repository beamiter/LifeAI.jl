#!/usr/bin/env julia
# Compare the same shape and tensors with frame batching disabled and enabled.
using BFloat16s: BFloat16
using CUDA, JSON3, LifeAI, Random, Statistics

function trial(qkv, ranges, budget)
    CUDA.synchronize()
    start = time_ns()
    y = LifeAI._qwen3_vl_frame_attention(qkv..., ranges; score_budget_bytes=budget)
    CUDA.synchronize()
    return (; y, ms=(time_ns() - start) / 1e6)
end

function measure(T)
    rng = MersenneTwister(157)
    shape = (64, 16, 48 * 64)
    qkv = ntuple(_ -> CuArray(T.(randn(rng, Float32, shape))), 3)
    ranges = [i:(i + 47) for i in 1:48:shape[3]]
    single = 1
    grouped = 16 * 1024^2
    reference = trial(qkv, ranges, single).y
    candidate = trial(qkv, ranges, grouped).y
    exact = isequal(Array(candidate), Array(reference))
    exact || error("frame grouping changed attention output for $T")
    pairs = map(1:10) do i
        GC.gc(true)
        a, b = isodd(i) ? (single, grouped) : (grouped, single)
        first = trial(qkv, ranges, a)
        second = trial(qkv, ranges, b)
        x, y = isodd(i) ? (first, second) : (second, first)
        (; sequential_ms=x.ms, grouped_ms=y.ms)
    end
    return (; dtype=string(T), exact, pairs, shape=collect(shape),
        sequential_ms=median(p.sequential_ms for p in pairs),
        grouped_ms=median(p.grouped_ms for p in pairs))
end

function main(args)
    length(args) == 1 || error("usage: OUTPUT_JSON")
    CUDA.functional() || error("CUDA required")
    results = map(measure, (Float32, BFloat16))
    open(only(args), "w") do io
        JSON3.pretty(io, (; device=CUDA.name(CUDA.device()), cuda=string(pkgversion(CUDA)),
            julia=string(VERSION), seed=157, temporal_groups=64, results))
        println(io)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
