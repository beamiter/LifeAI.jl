#!/usr/bin/env julia
# Plan one fixed audit before collecting labels. The example rate comes from Chapter 216.
module PlanShortlistAudit

using JSON3
import LifeAI
include("plan_shortlist_audit_report.jl")

function plan_rows(; misses=nothing, shortlist_rate=13/40, kwargs...)
    scenarios = isnothing(misses) ? (0:3) : (misses,)
    return [LifeAI.plan_continuation_shortlist_audit(m; shortlist_rate, kwargs...) for m in scenarios]
end

function write_csv(io, plans)
    println(io, join(keys(first(plans)), ','))
    for plan in plans
        println(io, join((something(x, "") for x in values(plan)), ','))
    end
end

function write_summary(io, plans)
    p = first(plans)
    println(io, "Miss rate limit $(p.max_miss), confidence $(p.confidence), question cap $(p.max_count)")
    println(io, "Assumed shortlist rate $(p.shortlist_rate), target probability $(p.assurance)")
    println(io, "Probability refers to collecting enough shortlists. It does not predict audit success.")
    for row in plans
        println(io, "Misses $(row.misses), required shortlists $(something(row.required_shortlists, "N/A")), " *
                    "upper miss rate $(something(row.upper_miss, "N/A")), questions $(something(row.questions, "N/A")), " *
                    "probability $(something(row.probability, "N/A")), status $(row.status)")
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/plan_shortlist_audit.jl [--misses M] [--max-miss R] " *
            "[--confidence C] [--shortlist-rate Q] [--assurance A] [--max-count N] [--json | --csv | --html]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "Default scenarios assume 0 to 3 misses. Use --misses for one scenario.")
        println(io, "Defaults are miss rate limit 0.1, confidence 0.95 and assumed shortlist rate 0.325.")
        return println(io, "Target probability of enough shortlists is 0.9. Search up to 1000000 questions.")
    end
    options, format = (;), :summary
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag in ("--json", "--csv", "--html") && format === :summary
            format = Symbol(flag[3:end])
        elseif flag in ("--misses", "--max-count", "--max-miss", "--confidence",
                       "--shortlist-rate", "--assurance") && i < length(args)
            key = Symbol(replace(flag[3:end], '-' => '_'))
            haskey(options, key) && throw(ArgumentError("duplicate option $flag"))
            i += 1
            kind = key in (:misses, :max_count) ? Int : Float64
            value = tryparse(kind, args[i])
            isnothing(value) && throw(ArgumentError("invalid value for $flag"))
            options = (; options..., key => value)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    plans = plan_rows(; options...)
    format === :json && return println(io, JSON3.write(plans))
    format === :csv && return write_csv(io, plans)
    format === :html && return write_html(io, plans)
    return write_summary(io, plans)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    PlanShortlistAudit.main(ARGS)
end
