# Julia host sampling only. No model weights or acceleration backend needed.
# Optionally pass an earlier sampling.jl to compare both warmed workspaces.
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "src", "generation", "sampling.jl"))

module Baseline
    isempty(ARGS) || include(abspath(only(ARGS)))
end

function measure_draw(draw)
    result = @timed draw()
    return (result.bytes, result.time)
end

function summarize_draws(measurements)
    return (; bytes=Int(median(first.(measurements))),
            median_us=round(median(last.(measurements)) * 1e6; digits=2))
end

function compare_draws(reference, reused)
    # Alternate the order so that both paths see similar CPU load.
    GC.gc()
    pairs = map(1:51) do i
        if isodd(i)
            (measure_draw(reference), measure_draw(reused))
        else
            second = measure_draw(reused)
            (measure_draw(reference), second)
        end
    end
    ref = summarize_draws(first.(pairs))
    result = summarize_draws(last.(pairs))
    return ref, result
end

function benchmark_workspace()
    logits = randn(Xoshiro(505), Float32, 151_936)
    workspace = _SamplingWorkspace()
    previous = isempty(ARGS) ? nothing : Baseline._SamplingWorkspace()
    println((; julia=VERSION, cpu=Sys.CPU_NAME, vocab_size=length(logits)))
    for (k, p) in ((1, 0.9f0), (40, 1f0), (40, 0.9f0), (256, 1f0),
                   (256, 0.9f0), (length(logits), 0.9f0))
        options = (; temperature=0.8f0, top_k=k, top_p=p, min_p=0.1f0)
        fresh() = _sampling_distribution(logits; options...)
        reused() = _sampling_distribution(logits; options..., workspace)
        baseline() = Baseline._sampling_distribution(logits; options..., workspace=previous)
        reference = previous === nothing ? fresh : baseline
        @assert isequal(fresh(), reused())
        previous === nothing || @assert isequal(baseline(), reused())
        ref, result = compare_draws(reference, reused)
        println(previous === nothing ? (; k, p, fresh=ref, reused=result) :
                                       (; k, p, baseline=ref, reused=result))
    end

    # The generic generation APIs used to create fresh scratch for every
    # token. Measure one warmed draw including the inverse CDF and RNG.
    left, right = Xoshiro(304), Xoshiro(304)
    sample = previous === nothing ? _sample_token : Baseline._sample_token
    request = _sampling_request(0.8f0, 40, 0.9f0, nothing)
    single() = sample(logits, left; temperature=0.8f0, top_k=40, top_p=0.9f0)
    repeated() = _sample_token(logits, right, request)
    @assert single() == repeated()
    single_step, request_step = compare_draws(single, repeated)
    @assert rand(left, UInt64) == rand(right, UInt64)
    println((; k=40, p=0.9f0, single_step, request_step))
end

benchmark_workspace()
