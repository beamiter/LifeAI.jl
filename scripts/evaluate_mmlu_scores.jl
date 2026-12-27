#!/usr/bin/env julia
# Replay the frozen Chapter 37 reference or the per-item log likelihoods
# written by scripts/run_qwen3_eval.jl. No model or tokenizer is needed.
module MMLUScoreReplay

using JSON3
import LifeAI

const FIXTURES = joinpath(@__DIR__, "..", "test", "episodes",
    "episode07_agent_closed_loop", "chapter37_qwen3_task_quality", "fixtures")

function frozen_items()
    tasks = LifeAI.load_eval_tasks(joinpath(FIXTURES, "eval_tasks.json"))
    reference = JSON3.read(read(joinpath(FIXTURES,
        "mmlu_loglikelihood_reference_qwen3_0_6b.json"), String))
    reference.tasks_sha256 == tasks.sha256 &&
        reference.protocol == "loglikelihood-unnormalized" &&
        length(reference.items) == length(tasks.mmlu) ||
        throw(ArgumentError("MMLU task set and reference do not match"))
    answers = Dict(item.id => item.answer_index for item in tasks.mmlu)
    return map(reference.items) do row
        index = pop!(answers, row.id, nothing)
        index !== nothing && index == row.answer_index ||
            throw(ArgumentError("unknown, repeated or mismatched MMLU item $(row.id)"))
        (; row.id, row.prompt_sha256, scores=row.logprobs, target=index + 1)
    end
end

function saved_items(io)
    seen = Set{String}()
    return map(Iterators.filter(line -> !isempty(strip(line)), eachline(io))) do line
        row = JSON3.read(line)
        row isa JSON3.Object && get(row, :protocol, nothing) == "mmlu_loglikelihood" ||
            throw(ArgumentError("expected an mmlu_loglikelihood record"))
        id = get(row, :id, nothing)
        id isa AbstractString && !isempty(strip(id)) && !(id in seen) ||
            throw(ArgumentError("missing or duplicate MMLU item ID: $id"))
        push!(seen, id)
        label = get(row, :expected, nothing)
        target = findfirst(==(label), LifeAI.MMLU_LETTERS)
        isnothing(target) && throw(ArgumentError("expected A, B, C or D for $id"))
        detail = get(row, :detail, nothing)
        detail isa JSON3.Object && haskey(detail, :logprobs) ||
            throw(ArgumentError("missing logprobs for $id"))
        (; id, prompt_sha256=get(row, :prompt_sha256, nothing), scores=detail.logprobs, target)
    end
end

function score_inputs(items)
    isempty(items) && throw(ArgumentError("no MMLU items to evaluate"))
    reports = map(items) do item
        scores = item.scores
        scores isa AbstractVector && length(scores) == length(LifeAI.MMLU_LETTERS) ||
            throw(ArgumentError("expected four MMLU log probabilities per question"))
        # The four labels are distinct. Use local IDs for A through D since
        # stored results contain sequence scores but no tokenizer vocabulary.
        rows = [(; token_ids=[i], logprob=score) for (i, score) in enumerate(scores)]
        (; ranking=:sum, results=rows)
    end
    return reports, [item.target for item in items]
end

function evaluate(path=nothing; temperature=1)
    items = isnothing(path) ? frozen_items() : open(saved_items, path)
    return LifeAI.evaluate_continuations(score_inputs(items)...; temperature)
end

function main(args)
    usage = "julia --project=. scripts/evaluate_mmlu_scores.jl [ITEMS.jsonl] [--temperature T]"
    args in (["-h"], ["--help"]) && return println(usage)
    path, temperature = nothing, 1.0
    i = 1
    while i <= length(args)
        if args[i] == "--temperature" && i < length(args)
            i += 1
            temperature = parse(Float64, args[i])
        elseif isnothing(path) && !startswith(args[i], "-")
            path = args[i]
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    q = evaluate(path; temperature)
    println((; q.temperature, q.count, q.correct, q.accuracy, q.mean_nll, q.mean_brier))
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUScoreReplay.main(ARGS)
end
