# Synthetic CPU scoring. Run from the repository root, optionally comparing
# against a trusted earlier implementation in the same Julia process.
#   git show 4599294:src/generation/hf_top_continuations.jl > /tmp/hf_top_before.jl
#   julia --project=. benchmarks/top_continuation_allocations.jl /tmp/hf_top_before.jl
using LifeAI
using Statistics: median

module TopAllocationBaseline
    using LifeAI: HFScoringPrompt, _hf_logprob_context, _hf_token_logprob,
        _hf_scoring_column, _hf_scored_continuation, _hf_prompt_continuations,
        _hf_path_order, _hf_output_path, _stable_topk_order, _strict_host_int, cpu_device
end

function top_trial(f)
    trial = @timed f()
    return (trial.bytes, trial.time)
end

function top_summary(trials)
    return (; bytes=Int(median(first.(trials))),
            median_us=round(1e6 * median(last.(trials)); digits=2))
end

function top_measure(current, baseline, expected)
    @assert isequal(current(), expected)
    baseline === nothing || @assert isequal(baseline(), expected)
    GC.gc()
    if baseline === nothing
        return (; current=top_summary([top_trial(current) for _ in 1:31]))
    end
    pairs = map(1:31) do i
        if isodd(i)
            (top_trial(baseline), top_trial(current))
        else
            second = top_trial(current)
            (top_trial(baseline), second)
        end
    end
    return (; baseline=top_summary(first.(pairs)), current=top_summary(last.(pairs)))
end

function benchmark_top_continuation_allocations()
    compare = isdefined(TopAllocationBaseline, :_hf_top_from_context)
    n, k = 8192, 8
    println((; julia=VERSION, cpu=Sys.CPU_NAME, candidates=n, k, trials=31))
    # All candidates share the same prefix. Lexicographically increasing
    # final IDs either win in the first k visits or keep replacing winners.
    for (label, depth, copies, ascending, ranking) in (
        (:single, 1, 1, false, :sum),
        (:reject, 2, 1, false, :sum),
        (:replace, 2, 1, true, :sum),
        (:long, 32, 1, false, :mean),
        (:duplicates, 32, 4, true, :mean),
    )
        prefix = fill(n, depth - 1)
        paths = [[prefix; cld(i, copies)] for i in 1:n]
        values = collect(range(-1f0, 1f0; length=n))
        ascending || reverse!(values)
        logits = reshape(values, :, 1, 1)
        advance(_, parent) = (logits, parent + 1)
        prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, n, depth, logits, 1)
        full = LifeAI.score_hf_continuations(prompt, paths; ranking)
        field = ranking === :sum ? :logprob : :mean_logprob
        indices = sortperm([getproperty(row, field) for row in full.results]; rev=true)[1:k]
        expected = (; prompt_ids=[1], indices, results=full.results[indices], ranking,
                    decode_steps=depth - 1)

        # Isolate the search from validation and copying of input token IDs,
        # then measure the complete reusable-prompt call with the same inputs.
        prepared = LifeAI._hf_prompt_continuations(prompt, paths, ranking)
        search(f) = () -> f(advance, copy(prompt.prompt_ids), prepared, prompt.context, 1, k)
        request(f) = () -> f(prompt, paths; k, ranking)
        old_search = compare ? search(TopAllocationBaseline._hf_top_from_context) : nothing
        old_request = compare ? request(TopAllocationBaseline.top_hf_continuations) : nothing
        kernel = top_measure(search(LifeAI._hf_top_from_context), old_search, expected)
        complete = top_measure(request(LifeAI.top_hf_continuations), old_request, expected)
        println((; label, depth, copies, ranking, kernel, complete))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || throw(ArgumentError("expected one trusted baseline path or no arguments"))
    isempty(ARGS) || Base.include(TopAllocationBaseline, abspath(only(ARGS)))
    # Julia 1.12 must see bindings introduced by the optional include above.
    Base.invokelatest(benchmark_top_continuation_allocations)
end
