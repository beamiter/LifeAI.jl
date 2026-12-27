#!/usr/bin/env julia
# Train the margin, audit it, calibrate sets on non-answers, then test.
module MMLUTriage

using JSON3
import LifeAI
include("mmlu_margin_audit.jl")
using .MMLUMarginAudit: Replay, question_groups, check_disjoint

function split_items(paths)
    if isempty(paths)
        items = Replay.frozen_items()
        groups = question_groups(items, 5)
        return items[groups .== 0], items[groups .== 1], items[groups .== 2], items[groups .>= 3]
    end
    length(paths) == 4 || throw(ArgumentError("supply four files or none"))
    return map(path -> open(Replay.saved_items, path), paths)
end

function evaluate(paths...; max_risk=0.25, confidence=0.95, coverage=0.9, temperature=1)
    parts = split_items(paths)
    check_disjoint(parts)
    train, review, sets, test = parts
    fit = LifeAI.fit_continuation_margin(Replay.score_inputs(train)...; max_risk)
    audit = LifeAI.audit_continuation_margin(fit, Replay.score_inputs(review)...; confidence)
    policy = LifeAI.fit_continuation_triage(audit, Replay.score_inputs(sets)...; coverage, temperature)
    evaluation = LifeAI.evaluate_continuation_triage(policy, Replay.score_inputs(test)...)
    return (; policy, evaluation, ids=[item.id for item in test])
end

function summary_fields(result)
    (; policy, evaluation) = result
    (; audit, calibration) = policy
    fit = audit.fit
    rank = isnothing(calibration) ? nothing : calibration.rank
    # Infinite thresholds include every choice. Keep their rank, since
    # a missing rank means there were no eligible calibration questions.
    threshold = isnothing(calibration) || !isfinite(calibration.threshold) ?
                nothing : calibration.threshold
    q = evaluation
    return (; fit=(; fit.count, fit.ranking, fit.max_risk, fit.min_margin),
            audit=(; audit.confidence, audit.count, audit.answered, audit.errors, audit.risk,
                     audit.upper_risk, audit.status, audit.passed),
            policy=(; policy.count, policy.calibration_count, policy.coverage, policy.temperature,
                      rank, threshold),
            evaluation=(; q.count, q.answered, q.correct, q.errors, q.risk, q.shortlisted,
                          q.shortlist_hits, q.shortlist_coverage, q.mean_shortlist_size, q.reviewed))
end

function write_predictions(io, result)
    # Expose only the choices to act on, in the original candidate order.
    for (id, row) in zip(result.ids, result.evaluation.results)
        choices = [LifeAI.MMLU_LETTERS[i] for i in row.indices]
        println(io, JSON3.write((; id, row.action, row.reason, choices)))
    end
end

function write_summary(io, result)
    p, q = result.policy, result.evaluation
    show_value(x) = something(x, "N/A")
    println(io, "Margin fit on $(p.audit.fit.count) questions, audit on $(p.audit.count), " *
                "status $(p.audit.status)")
    println(io, "Set calibration used $(p.calibration_count)/$(p.count) questions, " *
                "target coverage $(p.coverage), temperature $(p.temperature)")
    println(io, "Held-out questions $(q.count)")
    println(io, "Answered $(q.answered), errors $(q.errors), risk $(show_value(q.risk))")
    println(io, "Shortlisted $(q.shortlisted), hits $(q.shortlist_hits), " *
                "coverage among shortlists $(show_value(q.shortlist_coverage)), " *
                "mean size $(show_value(q.mean_shortlist_size))")
    println(io, "Review without choices $(q.reviewed)")
end

include("mmlu_triage_report.jl")

const TRIAGE_FLAGS = ("--max-risk", "--confidence", "--coverage", "--temperature")

function parse_options(args, usage, allowed=TRIAGE_FLAGS)
    files, format, options = String[], :summary, (;)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in allowed && i < length(args)
            key = Symbol(replace(arg[3:end], '-' => '_'))
            haskey(options, key) && throw(ArgumentError(usage))
            i += 1
            value = tryparse(Float64, args[i])
            !isnothing(value) && isfinite(value) || throw(ArgumentError("invalid value for $arg"))
            valid = key in (:max_risk, :max_miss) ? 0 <= value <= 1 :
                    key in (:confidence, :shortlist_confidence) ? 0 < value < 1 :
                    key === :coverage ? 0 < value <= 1 : value > 0
            valid || throw(ArgumentError("invalid value for $arg"))
            options = (; options..., key => value)
        elseif arg in ("--json", "--jsonl", "--html") && format === :summary
            format = Symbol(arg[3:end])
        elseif !startswith(arg, "-")
            push!(files, arg)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    return files, format, options
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/mmlu_triage.jl " *
            "[MARGIN.jsonl AUDIT.jsonl SETS.jsonl TEST.jsonl] [--max-risk R] " *
            "[--confidence C] [--coverage P] [--temperature T] [--json | --jsonl | --html]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "Use four independent files with unique IDs and prompt_sha256 values, or the 40/40/40/80 demo.")
        println(io, "Defaults are risk limit 0.25, confidence 0.95, set coverage 0.9 and temperature 1.")
        println(io, "Use --json for totals or --jsonl for decisions without targets or scores.")
        return println(io, "Use --html for an offline report without question IDs.")
    end
    files, format, options = parse_options(args, usage)
    result = evaluate(files...; options...)
    format === :html && return write_html(io, result)
    format === :json && return println(io, JSON3.write(summary_fields(result)))
    format === :jsonl && return write_predictions(io, result)
    return write_summary(io, result)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUTriage.main(ARGS)
end
