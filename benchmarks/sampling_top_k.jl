# Run against this checkout, or supply an older src/generation/sampling.jl
# as the sole argument. Time the in-place filter without copying the input.
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "src", "generation", "sampling.jl"))

module Baseline
    isempty(ARGS) || include(abspath(only(ARGS)))
end

function measure_top_k(filter!, label, logits, k, expected)
    scores, scratch = copy(logits), similar(logits)
    filter!(scores, scratch, k)
    @assert isequal(scores, expected)
    times = map(1:51) do _
        copyto!(scores, logits)
        @elapsed filter!(scores, scratch, k)
    end
    copyto!(scores, logits)
    bytes = @allocated filter!(scores, scratch, k)
    println((; label, k, median_us=round(1e6 * median(times); digits=2), bytes))
end

function compare_top_k(label, logits, k)
    # Numeric ties, including signed zeros, keep the earliest vocabulary IDs.
    ids = sortperm(logits; lt=(>))[1:k]
    expected = fill(-Inf32, length(logits))
    expected[ids] = logits[ids]
    if !isempty(ARGS)
        measure_top_k(Baseline._sampling_top_k!, "baseline $label", logits, k, expected)
    end
    measure_top_k(_sampling_top_k!, label, logits, k, expected)
end

println((; julia=VERSION, cpu=Sys.CPU_NAME))
n = 151_936
logits = randn(Xoshiro(505), Float32, n)
for k in (32, 40, 50, 256)
    compare_top_k("random", logits, k)
end
compare_top_k("ascending then descending", [-Float32(abs(i - n ÷ 2)) for i in 1:n], 40)
compare_top_k("off-centre peak", [-Float32(abs(i - n ÷ 8)) for i in 1:n], 40)
# A long flat prefix can hide a later peak from the initial window search.
compare_top_k("flat then rising", vcat(zeros(Float32, n - 10_000),
    Float32.(1:9_900), zeros(Float32, 100)), 40)
