# CPU scoring with synthetic logits. The MMLU measurement includes tokenization
# and a stubbed forward. Neither the model nor its weights are needed.
# Set LIFEAI_BENCHMARK_MMLU_GENERAL=true to also measure allocations for the
# multi-token path once after warm-up. Its logits span the complete prompt.
# To compare against the previous implementation:
#   mkdir -p /tmp/lifeai-before
#   git archive ffa350b src | tar -x -C /tmp/lifeai-before
#   julia --project=. benchmarks/qwen3_logprobs.jl /tmp/lifeai-before/src
using LifeAI
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "test", "episodes", "episode07_agent_closed_loop",
                 "chapter37_qwen3_task_quality", "mmlu_tokenizer_fixture.jl"))

module LogprobBaseline
    using LifeAI: GPTModel, HFQwen3Tokenizer, encode
    using BFloat16s: BFloat16
    if !isempty(ARGS)
        root = abspath(only(ARGS))
        include(joinpath(root, "generation", "sampling.jl"))
        include(joinpath(root, "generation", "stable_topk.jl"))
        include(joinpath(root, "generation", "hf_text_generation.jl"))
        include(joinpath(root, "eval", "task_quality.jl"))
    end
end

function logprob_trials(f)
    trial = @timed f()
    return (trial.bytes, trial.time)
end

function logprob_summary(trials)
    return (; bytes=Int(median(first.(trials))),
            median_us=round(1e6 * median(last.(trials)); digits=2))
end

function benchmark_logprobs(label, current, baseline, matches)
    result = current()
    baseline === nothing || @assert matches(result, baseline())
    GC.gc()
    if baseline === nothing
        trials = [logprob_trials(current) for _ in 1:51]
        println((; label, current=logprob_summary(trials)))
        return
    end
    trials = map(1:51) do i
        if isodd(i)
            (logprob_trials(baseline), logprob_trials(current))
        else
            second = logprob_trials(current)
            (logprob_trials(baseline), second)
        end
    end
    println((; label, baseline=logprob_summary(first.(trials)),
             current=logprob_summary(last.(trials))))
end

function benchmark_mmlu_general(item, vocab_size)
    tokenizer = mktempdir(dir -> LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(dir)))
    prompt = LifeAI.mmlu_loglikelihood_prompt(item(LifeAI))
    n = length(LifeAI.encode(tokenizer, prompt; add_special_tokens=false))
    # The byte tokenizer splits each completion into a space and a letter.
    logits = randn(Xoshiro(199), Float32, vocab_size, n + 2, 1)
    forward(_, _, _) = (; logits)
    mmlu(M, score=M.mmlu_loglikelihood_scores, question=item(M)) = () -> score(
        nothing, nothing, tokenizer, question; path=:general, forward)
    current = mmlu(LifeAI)
    result = current()
    if isempty(ARGS)
        println((; label=:mmlu_general, prompt_tokens=n, current_bytes=@allocated current()))
        return
    end
    baseline = mmlu(LogprobBaseline)
    reference = baseline()
    @assert result[1] ≈ reference[1] && result[2] == reference[2] == n
    baseline_bytes = @allocated baseline()
    current_bytes = @allocated current()
    println((; label=:mmlu_general, prompt_tokens=n, baseline_bytes, current_bytes))
end

function benchmark_qwen3_logprobs()
    raw = randn(Xoshiro(199), Float32, 151_936)
    logits = reshape(raw, :, 1, 1)
    forward(_, _, _) = (; logits)
    tokenizer = mktempdir(mmlu_tokenizer_fixture)
    item(M) = M.MMLUItem("toy", "mathematics", "What is 2 + 2?", ["3", "4", "5", "6"], 1)
    mmlu(M, score=M.mmlu_loglikelihood_scores, question=item(M)) = () -> score(
        nothing, nothing, tokenizer, question; path=:fast, forward)
    trace(M, count, run=M._hf_logprob_trace) = () -> run((; token_id=100), raw, count)
    previous(f) = isempty(ARGS) ? nothing : f(LogprobBaseline)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, vocab_size=length(raw), dtype=eltype(raw)))
    benchmark_logprobs(:mmlu_fast, mmlu(LifeAI), previous(mmlu),
                       (a, b) -> a[1] ≈ b[1] && a[2] == b[2])
    for count in (0, 3)
        benchmark_logprobs(Symbol("trace_", count), trace(LifeAI, count),
                           previous(M -> trace(M, count)), isequal)
    end
    if get(ENV, "LIFEAI_BENCHMARK_MMLU_GENERAL", "") == "true"
        benchmark_mmlu_general(item, length(raw))
    end
end

benchmark_qwen3_logprobs()
