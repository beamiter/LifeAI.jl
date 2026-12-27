# Synthetic CPU scores. Run with julia --project=. benchmarks/continuation_calibration.jl
import LifeAI
using Random: Xoshiro
using Statistics: median

function calibration_benchmark()
    rng = Xoshiro(209)
    n, rounds = 1024, 15
    temperatures = collect(0.5:0.5:6.0)
    labels = [1, 2, 3, 4, 5, 6, 2, 5]
    targets = Union{Nothing,Int}[i % 8 == 0 ? nothing : rand(rng, 1:8) for i in 1:n]
    reports = map(1:n) do i
        scores = -3 .- 6 .* rand(rng, 6)
        # Mix easy and uncertain questions. Repeated labels share a score.
        if i % 3 == 0 && !isnothing(targets[i])
            scores[labels[targets[i]]] = -1.0
        end
        results = map(labels) do id
            token_ids = fill(id, mod1(id, 4))
            logprob = scores[id]
            (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
        end
        (; ranking=isodd(i) ? :sum : :mean, results)
    end

    function separate()
        trials = map(temperatures) do temperature
            result = LifeAI.evaluate_continuations(reports, targets; temperature)
            (; temperature, result.mean_nll, result.mean_brier)
        end
        return (; argmin(t -> t.mean_nll, trials).temperature, trials)
    end
    fit() = LifeAI.fit_continuation_temperature(reports, targets; temperatures)
    expected = separate()
    function sample(f)
        run = @timed f()
        # Check both losses across the full grid outside the timed interval.
        @assert run.value.temperature == expected.temperature
        @assert length(run.value.trials) == length(temperatures)
        for (a, b) in zip(expected.trials, run.value.trials)
            @assert a.temperature == b.temperature
            @assert a.mean_nll ≈ b.mean_nll && a.mean_brier ≈ b.mean_brier
        end
        return (run.time, run.bytes)
    end
    sample(separate)
    sample(fit)
    GC.gc()
    pairs = map(1:rounds) do i
        isodd(i) && return (sample(separate), sample(fit))
        fitted = sample(fit)
        return (sample(separate), fitted)
    end
    summarize(samples) = (; median_ms=round(1000 * median(first.(samples)); digits=3),
                            bytes=Int(median(last.(samples))))
    println((; julia=VERSION, cpu=Sys.CPU_NAME, questions=n, covered=count(!isnothing, targets),
             temperatures=length(temperatures), rounds, expected.temperature,
             separate=summarize(first.(pairs)), fit=summarize(last.(pairs))))
end

if abspath(PROGRAM_FILE) == @__FILE__
    calibration_benchmark()
end
