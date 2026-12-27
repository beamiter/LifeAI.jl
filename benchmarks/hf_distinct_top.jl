# CPU only, no weights. Run with julia --project=. benchmarks/hf_distinct_top.jl
include("hf_candidate_reuse.jl")

# Reproduce the Chapter 204 single-token search on the same prepared input.
# For distinct queries, give both selectors the cached first occurrences.
# Both must return complete, independently owned reports in original indices.
function _materialized_top(prompt, plan, k, distinct)
    paths = distinct ? plan._distinct : plan._paths
    return lock(prompt.guard) do
        scores = [LifeAI._hf_token_logprob(prompt.context, only(ids)) for ids in paths]
        indices = collect(LifeAI._stable_topk_order(scores, k))
        results = [LifeAI._hf_scored_continuation(copy(paths[i]), [scores[i]]) for i in indices]
        if distinct
            for i in eachindex(indices)
                indices[i] = plan._original[indices[i]]
            end
        end
        return (; prompt_ids=copy(prompt.prompt_ids), indices, results, ranking=:sum, decode_steps=0)
    end
end

function benchmark_distinct_top(; trials=31)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, trials))
    for n in (2048, 65_536), copies in (1, 4)
        width = n ÷ copies
        paths = [[cld(i, copies)] for i in 1:n]
        shuffle!(Xoshiro(205), paths)
        logits = reshape(collect(range(-1f0, 1f0; length=width)), :, 1, 1)
        advance(_, _) = error("single-token candidates should not decode")
        prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, width, 1, logits, nothing)
        plan = LifeAI.prepare_hf_candidates(prompt, paths)
        distinct = copies > 1
        for k in (2, 8, 64)
            materialized() = _materialized_top(prompt, plan, k, distinct)
            streaming() = LifeAI.top_hf_continuations(prompt, plan; k, distinct)
            # _candidate_compare checks equality, warms up both paths and
            # alternates their order, excluding prompt and candidate setup.
            times = _candidate_compare(materialized, streaming, trials)
            println((; n, copies, distinct, k, materialized=times.raw, streaming=times.reused))
        end
    end
    _HF_CANDIDATE_RESULT[] = nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    benchmark_distinct_top()
end
