#!/usr/bin/env julia
# Audit the fixed, displayed shortlists separately from the answer margin.
module MMLUShortlistAudit

using JSON3
import LifeAI
include("mmlu_triage.jl")
using .MMLUTriage: Replay, question_groups, check_disjoint, write_predictions

function split_items(paths)
    if isempty(paths)
        items = Replay.frozen_items()
        groups = question_groups(items, 5)
        return ntuple(i -> items[groups .== (i - 1)], 5)
    end
    length(paths) == 5 || throw(ArgumentError("supply five files or none"))
    return map(path -> open(Replay.saved_items, path), paths)
end

function evaluate(paths...; max_risk=0.25, confidence=0.95, coverage=0.9, temperature=1,
                  max_miss=0.1, shortlist_confidence=0.95)
    parts = split_items(paths)
    check_disjoint(parts)
    train, review, sets, shortlists, test = parts
    fit = LifeAI.fit_continuation_margin(Replay.score_inputs(train)...; max_risk)
    answers = LifeAI.audit_continuation_margin(fit, Replay.score_inputs(review)...; confidence)
    policy = LifeAI.fit_continuation_triage(answers, Replay.score_inputs(sets)...; coverage, temperature)
    audit = LifeAI.audit_continuation_shortlists(policy, Replay.score_inputs(shortlists)...;
                                                max_miss, confidence=shortlist_confidence)
    held_out = Replay.score_inputs(test)
    before = LifeAI.evaluate_continuation_triage(policy, held_out...)
    evaluation = LifeAI.evaluate_continuation_triage(audit, held_out...)
    return (; audit, before, evaluation, ids=[item.id for item in test])
end

function summary_fields(result)
    a = result.audit
    # Retain the triage summary schema, including the original answer audit.
    fields(q) = MMLUTriage.summary_fields((; policy=a.policy, evaluation=q))
    (; fit, audit, policy, evaluation) = fields(result.evaluation)
    shortlist_audit = (; a.max_miss, a.confidence, a.count, a.shortlisted, a.misses,
                         a.miss_rate, a.upper_miss, a.status, a.passed)
    return (; fit, audit, policy, shortlist_audit, before=fields(result.before).evaluation, evaluation)
end

function write_summary(io, result)
    a = result.audit
    show_value(x) = something(x, "N/A")
    println(io, "Answer audit $(a.policy.audit.status), set calibration on " *
                "$(a.policy.calibration_count)/$(a.policy.count) questions")
    println(io, "Shortlist audit $(a.status), shortlisted $(a.shortlisted)/$(a.count), " *
                "misses $(a.misses), miss rate $(show_value(a.miss_rate))")
    println(io, "One-sided upper miss rate $(show_value(a.upper_miss)) at confidence " *
                "$(a.confidence), limit $(a.max_miss)")
    for (name, q) in (("Before", result.before), ("After", result.evaluation))
        println(io, "$name on $(q.count) held-out questions, answered $(q.answered), " *
                    "errors $(q.errors), shortlisted $(q.shortlisted), hits $(q.shortlist_hits), " *
                    "review without choices $(q.reviewed)")
    end
end

include("mmlu_shortlist_audit_report.jl")

function main(args; io=stdout)
    usage = "julia --project=. scripts/mmlu_shortlist_audit.jl " *
            "[MARGIN.jsonl AUDIT.jsonl SETS.jsonl SHORTLISTS.jsonl TEST.jsonl] " *
            "[--max-risk R] [--confidence C] [--coverage P] [--temperature T] " *
            "[--max-miss M] [--shortlist-confidence S] [--json | --jsonl | --html]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "Use five independent files with unique IDs and prompt_sha256 values, or five groups of 40.")
        println(io, "Defaults are answer risk limit 0.25, confidence 0.95, set coverage 0.9, temperature 1.")
        println(io, "The shortlist audit uses miss rate limit 0.1 and confidence 0.95.")
        println(io, "Use --json for totals or --jsonl for final decisions without labels or scores.")
        return println(io, "Use --html for an offline report without question IDs.")
    end
    allowed = (MMLUTriage.TRIAGE_FLAGS..., "--max-miss", "--shortlist-confidence")
    files, format, options = MMLUTriage.parse_options(args, usage, allowed)
    result = evaluate(files...; options...)
    format === :html && return write_html(io, result)
    format === :json && return println(io, JSON3.write(summary_fields(result)))
    format === :jsonl && return write_predictions(io, result)
    return write_summary(io, result)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUShortlistAudit.main(ARGS)
end
