# Julia host sampling only. No model weights or acceleration backend needed.
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "src", "generation", "sampling.jl"))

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
    println((; julia=VERSION, cpu=Sys.CPU_NAME, vocab_size=length(logits)))
    for k in (1, 40, 256, length(logits))
        options = (; temperature=0.8f0, top_k=k, top_p=0.9f0, min_p=0.1f0)
        fresh() = _sampling_distribution(logits; options...)
        reused() = _sampling_distribution(logits; options..., workspace)
        @assert isequal(fresh(), reused())
        # Alternate the order so that both paths see similar CPU load.
        GC.gc()
        pairs = map(1:51) do i
            if isodd(i)
                (measure_distribution(fresh), measure_distribution(reused))
            else
                second = measure_distribution(reused)
                (measure_distribution(fresh), second)
            end
        end
        println((; k, fresh=summarize_draws(first.(pairs)), reused=summarize_draws(last.(pairs))))
    end
end

benchmark_workspace()
