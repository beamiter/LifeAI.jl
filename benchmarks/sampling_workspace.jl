# Julia host sampling only. No model weights or acceleration backend needed.
# Optionally pass an earlier sampling.jl to compare both warmed workspaces.
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "src", "generation", "sampling.jl"))

module Baseline
    isempty(ARGS) || include(abspath(only(ARGS)))
end

function measure_distribution(draw)
    result = @timed draw()
    return (result.bytes, result.time)
end

function summarize_draws(measurements)
    return (; bytes=Int(median(first.(measurements))),
            median_us=round(median(last.(measurements)) * 1e6; digits=2))
end

function benchmark_workspace()
    logits = randn(Xoshiro(505), Float32, 151_936)
    workspace = _SamplingWorkspace()
    previous = isempty(ARGS) ? nothing : Baseline._SamplingWorkspace()
    println((; julia=VERSION, cpu=Sys.CPU_NAME, vocab_size=length(logits)))
    for k in (1, 40, 256, length(logits))
        options = (; temperature=0.8f0, top_k=k, top_p=0.9f0, min_p=0.1f0)
        fresh() = _sampling_distribution(logits; options...)
        reused() = _sampling_distribution(logits; options..., workspace)
        baseline() = Baseline._sampling_distribution(logits; options..., workspace=previous)
        reference = previous === nothing ? fresh : baseline
        @assert isequal(fresh(), reused())
        previous === nothing || @assert isequal(baseline(), reused())
        # Alternate the order so that both paths see similar CPU load.
        GC.gc()
        pairs = map(1:51) do i
            if isodd(i)
                (measure_distribution(reference), measure_distribution(reused))
            else
                second = measure_distribution(reused)
                (measure_distribution(reference), second)
            end
        end
        ref = summarize_draws(first.(pairs))
        result = summarize_draws(last.(pairs))
        println(previous === nothing ? (; k, fresh=ref, reused=result) :
                                       (; k, baseline=ref, reused=result))
    end
end

benchmark_workspace()
