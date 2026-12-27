#!/usr/bin/env julia
# Replay fixed MMLU scores over several conformal coverage targets.
module MMLUCoverageCurve

import LifeAI
include("compare_mmlu_splits.jl")
using .MMLUSplitComparison: Replay, question_groups
include("mmlu_coverage_report.jl")

function evaluate(path=nothing; groups=5, kwargs...)
    items = isnothing(path) ? Replay.frozen_items() : open(Replay.saved_items, path)
    assignments = question_groups(items, groups)
    reports, targets = Replay.score_inputs(items)
    return LifeAI.evaluate_continuation_curve(reports, targets, assignments; kwargs...)
end

function write_csv(io, points)
    println(io, join(keys(first(points)), ','))
    for point in points
        println(io, join(values(point), ','))
    end
end

function summary_report(io, curve)
    (; count, group_count, temperature, points) = curve
    println(io, "$count questions, $group_count calibration groups, temperature $temperature")
    if group_count > 2
        println(io, "The evaluation sets overlap. Each question appears in $(group_count - 1) held-out evaluations.")
    end
    println(io, "Kept and excluded are means per evaluation. The last columns count questions.")
    println(io, "A narrow hit keeps the correct answer and excludes at least one option.")
    println(io, "Target    Observed coverage     Groups below   Kept     Excluded   Always narrow hit   Always empty")
    for p in points
        observed = "$(round(p.min_coverage; digits=5)) to $(round(p.max_coverage; digits=5))"
        println(io, rpad(p.target, 9), " ", rpad(observed, 22),
                rpad("$(p.below_target_groups)/$group_count", 15),
                rpad(round(p.mean_size; digits=4), 9), rpad(round(p.mean_excluded; digits=4), 11),
                rpad(p.always_narrow_hit, 20), p.always_empty)
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/mmlu_coverage_curve.jl [ITEMS.jsonl] " *
            "[--groups K] [--temperature T] [--coverages 0.5,0.8,0.9] [--csv | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    path, format, options = nothing, :summary, (;)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--groups" && i < length(args) && !haskey(options, :groups)
            i += 1
            groups = tryparse(Int, args[i])
            isnothing(groups) && throw(ArgumentError(usage))
            options = (; options..., groups)
        elseif arg == "--temperature" && i < length(args) && !haskey(options, :temperature)
            i += 1
            options = (; options..., temperature=parse(Float64, args[i]))
        elseif arg == "--coverages" && i < length(args) && !haskey(options, :coverages)
            i += 1
            options = (; options..., coverages=parse.(Float64, split(args[i], ','; keepempty=true)))
        elseif arg in ("--csv", "--html") && format === :summary
            format = arg == "--csv" ? :csv : :html
        elseif isnothing(path) && !startswith(arg, "-")
            path = arg
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    curve = evaluate(path; options...)
    format === :csv && return write_csv(io, curve.points)
    format === :html && return write_html(io, curve)
    return summary_report(io, curve)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUCoverageCurve.main(ARGS)
end
