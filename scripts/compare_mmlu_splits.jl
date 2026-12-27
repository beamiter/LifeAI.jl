#!/usr/bin/env julia
# Rotate the calibration group over one fixed collection of MMLU scores.
module MMLUSplitComparison

using JSON3
import LifeAI
include("calibrate_mmlu_scores.jl")
const Replay = MMLUCalibration.MMLUScoreReplay

function question_groups(items, groups)
    groups isa Integer && !(groups isa Bool) && 2 <= groups <= length(items) ||
        throw(ArgumentError("groups must be an integer from 2 to the number of questions"))
    k = Int(groups)
    buckets = [Int[] for _ in 1:k]
    assignments = map(eachindex(items)) do i
        id = items[i].id
        suffix = last(rsplit(id, '/'; limit=2))
        number = tryparse(Int, suffix)
        !isnothing(number) && all(c -> '0' <= c <= '9', suffix) ||
            throw(ArgumentError("expected a decimal question number at the end of $id"))
        group = number % k
        push!(buckets[group + 1], i)
        group
    end
    # The replay loader already rejects duplicate IDs. Check for a prompt
    # repeated under another ID whenever the records include its digest.
    seen = Set{String}()
    for bucket in buckets
        isempty(bucket) && throw(ArgumentError("every remainder must have a calibration group"))
        hashes = MMLUCalibration.prompt_hashes(view(items, bucket))
        isdisjoint(seen, hashes) || throw(ArgumentError("groups share a prompt hash"))
        union!(seen, hashes)
    end
    return assignments
end

function evaluate(path=nothing; groups=5, coverage=0.9, temperature=1)
    items = isnothing(path) ? Replay.frozen_items() : open(Replay.saved_items, path)
    assignments = question_groups(items, groups)
    reports, targets = Replay.score_inputs(items)
    result = LifeAI.evaluate_continuation_splits(reports, targets, assignments;
                                                 coverage, temperature)
    return (; result..., ids=[item.id for item in items])
end

function write_csv(io, splits)
    println(io, "remainder,calibration_count,evaluation_count,rank,threshold,hits,coverage," *
                "mean_size,size_0,size_1,size_2,size_3,size_4,singleton_hits")
    for s in splits
        sizes = ntuple(i -> get(s.size_counts, i - 1, 0), 5)
        println(io, join((s.group, s.calibration_count, s.count, s.rank, s.threshold, s.hits,
                          s.coverage, s.mean_size, sizes..., s.singleton_hits), ','))
    end
end

function write_questions(io, comparison)
    attempts = length(comparison.splits) - 1
    for (id, row) in zip(comparison.ids, comparison.results)
        println(io, JSON3.write((; id, row.group, row.hits, attempts, row.min_size, row.max_size)))
    end
end

function summary_report(io, comparison)
    (; count, coverage, temperature, splits, results) = comparison
    attempts = length(splits) - 1
    println(io, "$count questions, $(length(splits)) groups, requested coverage $coverage, temperature $temperature")
    println(io, "Held-out evaluations per question $attempts")
    attempts > 1 && println(io, "The evaluation sets overlap. Repeated outcomes are dependent.")
    for s in splits
        println(io, "Group $(s.group) calibrated on $(s.calibration_count) questions, " *
                    "$(s.hits)/$(s.count) hits, coverage $(s.coverage), mean size $(s.mean_size)")
    end
    low, high = extrema(s -> s.coverage, splits)
    changed = Base.count(r -> 0 < r.hits < attempts, results)
    resized = Base.count(r -> r.min_size != r.max_size, results)
    println(io, "Observed coverage range $low to $high")
    println(io, "Questions with changing hit status $changed/$count")
    println(io, "Questions with changing set size $resized/$count")
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_mmlu_splits.jl [ITEMS.jsonl] " *
            "[--groups K] [--coverage C] [--temperature T] [--csv | --jsonl]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    path, format = nothing, :summary
    groups, coverage, temperature = 5, 0.9, 1.0
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--groups" && i < length(args)
            i += 1
            groups = tryparse(Int, args[i])
            isnothing(groups) && throw(ArgumentError(usage))
        elseif arg == "--coverage" && i < length(args)
            i += 1
            coverage = parse(Float64, args[i])
        elseif arg == "--temperature" && i < length(args)
            i += 1
            temperature = parse(Float64, args[i])
        elseif arg in ("--csv", "--jsonl") && format === :summary
            format = arg == "--csv" ? :csv : :jsonl
        elseif isnothing(path) && !startswith(arg, "-")
            path = arg
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    comparison = evaluate(path; groups, coverage, temperature)
    format === :csv && return write_csv(io, comparison.splits)
    format === :jsonl && return write_questions(io, comparison)
    return summary_report(io, comparison)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUSplitComparison.main(ARGS)
end
