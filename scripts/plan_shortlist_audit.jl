#!/usr/bin/env julia
# Plan one fixed audit before collecting labels. The example rate comes from Chapter 216.
module PlanShortlistAudit

using JSON3
# Reuse the package's planning code without initializing model or GPU backends.
include(joinpath(@__DIR__, "..", "src", "eval", "continuation_statistics.jl"))
include(joinpath(@__DIR__, "..", "src", "eval", "shortlist_planning.jl"))
include(joinpath(@__DIR__, "..", "src", "eval", "shortlist_budget.jl"))
include("plan_shortlist_audit_report.jl")

function plan_rows(; misses=nothing, questions=nothing, pilot=nothing, shortlist_rate=nothing,
                    pilot_confidence=nothing, kwargs...)
    if isnothing(questions)
        compute = plan_continuation_shortlist_audit
        scenarios = isnothing(misses) ? (0:3) : (misses,)
    else
        isnothing(misses) && !haskey(kwargs, :max_count) ||
            throw(ArgumentError("--questions cannot be combined with --misses or --max-count"))
        compute, scenarios = continuation_shortlist_budget, questions
    end
    if isnothing(pilot)
        isnothing(pilot_confidence) || throw(ArgumentError("--pilot-confidence requires --pilot"))
        rate = something(shortlist_rate, 13/40)
        return [compute(x; shortlist_rate=rate, kwargs...) for x in scenarios]
    end
    isnothing(shortlist_rate) || throw(ArgumentError("choose either --pilot or --shortlist-rate"))
    return [compute(x, pilot...; pilot_confidence=something(pilot_confidence, 0.95), kwargs...)
            for x in scenarios]
end

function write_csv(io, plans)
    println(io, join(keys(first(plans)), ','))
    for plan in plans
        println(io, join((something(x, "") for x in values(plan)), ','))
    end
end

function write_summary(io, plans)
    p = first(plans)
    cap = haskey(p, :max_count) ? ", question cap $(p.max_count)" : ""
    println(io, "Miss rate limit $(p.max_miss), confidence $(p.confidence)$cap")
    if haskey(p, :pilot_questions)
        println(io, "Pilot $(p.pilot_shortlisted)/$(p.pilot_questions), observed rate $(p.observed_rate)")
        println(io, "One-sided lower rate $(p.shortlist_rate) at confidence $(p.pilot_confidence), " *
                    "target probability $(p.assurance)")
    else
        println(io, "Assumed shortlist rate $(p.shortlist_rate), target probability $(p.assurance)")
    end
    println(io, "Probability refers to collecting enough shortlists. It does not predict audit success.")
    for row in plans
        if haskey(row, :miss_budget)
            comparison = haskey(row, :observed_shortlists) ?
                ", at observed rate $(row.observed_shortlists) shortlists, miss budget $(something(row.observed_miss_budget, "N/A"))" : ""
            println(io, "Questions $(row.questions), shortlists $(row.shortlists), " *
                        "probability $(something(row.probability, "N/A")), miss budget $(something(row.miss_budget, "N/A")), " *
                        "upper miss rate $(something(row.upper_miss, "N/A")), " *
                        "zero-miss upper rate $(something(row.zero_miss_upper, "N/A")), status $(row.status)$comparison")
            continue
        end
        comparison = haskey(row, :observed_questions) ?
            ", questions at observed rate $(something(row.observed_questions, "N/A"))" : ""
        println(io, "Misses $(row.misses), required shortlists $(something(row.required_shortlists, "N/A")), " *
                    "upper miss rate $(something(row.upper_miss, "N/A")), questions $(something(row.questions, "N/A")), " *
                    "probability $(something(row.probability, "N/A")), status $(row.status)$comparison")
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/plan_shortlist_audit.jl [[--misses M] [--max-count N] | --questions N[,N...]] " *
            "[--max-miss R] " *
            "[--confidence C] [--shortlist-rate Q | --pilot H/N [--pilot-confidence C]] " *
            "[--assurance A] [--json | --csv | --html]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "Default scenarios assume 0 to 3 misses. Use --misses for one scenario.")
        println(io, "For fixed budgets use --questions 164,264 to find the maximum tolerated misses.")
        println(io, "Defaults are miss rate limit 0.1, confidence 0.95 and assumed shortlist rate 0.325.")
        println(io, "Use --pilot 13/40 for a conservative rate from 13 displays in 40 independent pilot questions.")
        println(io, "The one-sided pilot confidence defaults to 0.95. Use fresh questions for the audit.")
        return println(io, "Target probability of enough shortlists is 0.9. Search up to 1000000 questions.")
    end
    options, format = (;), :summary
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag in ("--json", "--csv", "--html") && format === :summary
            format = Symbol(flag[3:end])
        elseif flag == "--questions" && i < length(args)
            haskey(options, :questions) && throw(ArgumentError("duplicate option --questions"))
            i += 1
            counts = [tryparse(Int, s) for s in split(args[i], ',')]
            !any(isnothing, counts) && allunique(counts) ||
                throw(ArgumentError("--questions expects distinct integer counts, e.g. 164,264"))
            options = (; options..., questions=counts)
        elseif flag == "--pilot" && i < length(args)
            haskey(options, :pilot) && throw(ArgumentError("duplicate option --pilot"))
            i += 1
            fields = split(args[i], '/')
            counts = map(x -> tryparse(Int, x), fields)
            length(counts) == 2 && !any(isnothing, counts) ||
                throw(ArgumentError("--pilot expects displayed/total counts, e.g. 13/40"))
            options = (; options..., pilot=Tuple(counts))
        elseif flag in ("--misses", "--max-count", "--max-miss", "--confidence",
                       "--shortlist-rate", "--assurance", "--pilot-confidence") && i < length(args)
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
