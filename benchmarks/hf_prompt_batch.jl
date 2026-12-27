# CPU. No arguments for synthetic scores, or supply a Qwen3-0.6B checkpoint.
# OPENBLAS_NUM_THREADS=1 julia --project=. benchmarks/hf_prompt_batch.jl [MODEL_DIR]
include("hf_candidate_reuse.jl")

function compare_prompts(prompts, candidates; k=8, trials=31)
    plan = LifeAI.prepare_hf_candidates(first(prompts), candidates)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, prompts=length(prompts),
              candidates=length(plan), plan.longest, k, trials))
    score(p, c) = LifeAI.score_hf_continuations(p, c)
    top(p, c) = LifeAI.top_hf_continuations(p, c; k, distinct=true)
    for (operation, f) in ((:score, score), (:distinct_top, top))
        # All three calls return the same independent reports. Compare
        # raw inputs first, then show the cost with preparation amortized.
        separate() = [f(p, candidates) for p in prompts]
        grouped() = f(prompts, candidates)
        prepared() = f(prompts, plan)
        @assert isequal(grouped(), prepared())
        GC.gc()
        pair = _candidate_compare(separate, grouped, trials)
        _candidate_trial(prepared)
        cached = _candidate_summary([_candidate_trial(prepared) for _ in 1:trials])
        println((; operation, separate=pair.raw, grouped=pair.reused, prepared=cached))
    end
    _HF_CANDIDATE_RESULT[] = nothing
end

function synthetic_prompt_batch()
    n = 2048
    paths = [[fill(1, 7); cld(i, 4)] for i in 1:n]
    shuffle!(Xoshiro(206), paths)
    prompts = map(1:8) do i
        logits = reshape(randn(Xoshiro(i), Float32, 512), :, 1, 1)
        advance(_, parent) = (logits, parent + 1)
        LifeAI._hf_scoring_prompt(advance, [i], nothing, 512, 8, logits, 1)
    end
    compare_prompts(prompts, paths)
end

function qwen3_prompt_batch(dir)
    spec = LifeAI.qwen3_dense_spec(:qwen3_0_6b)
    bundle = LifeAI.load_hf_qwen3_bundle(dir; variant=spec.variant,
        revision=spec.revision, max_seq_len=256)
    questions = ["法国的首都是哪座城市？", "日本的首都是哪座城市？", "中国的首都是哪座城市？"]
    prompts = map(questions) do question
        messages = [(role="user", content=question * "只输出城市名并加句号。")]
        text = LifeAI.apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
        LifeAI.prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=2)
    end
    cities = ["北京。", "东京。", "巴黎。", "巴黎。"]
    for ranking in (:sum, :mean)
        full = LifeAI.score_hf_continuations(prompts, cities; ranking)
        best = LifeAI.top_hf_continuations(prompts, cities; k=2, ranking, distinct=true)
        for (i, prompt) in pairs(prompts)
            @assert full[i] == LifeAI.score_hf_continuations(prompt, cities; ranking)
            @assert best[i] == LifeAI.top_hf_continuations(prompt, cities; k=2, ranking, distinct=true)
            @assert best[i].results == full[i].results[best[i].indices]
            @assert first(best[i].indices) == full[i].best_index
            println((; question=questions[i], ranking, answers=cities[best[i].indices],
                      steps=best[i].decode_steps, exhaustive=full[i].decode_steps))
        end
    end
    # Isolate repeated tokenization from decoder time on these same prompts.
    codes = [string.(collect('0':'9')); string.(collect('A':'Z')); string.(collect('a':'z')); "5"]
    @assert LifeAI.prepare_hf_candidates(bundle, codes).longest == 1
    compare_prompts(prompts, codes; k=5)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("expected an optional Qwen3-0.6B model directory")
    isempty(ARGS) ? synthetic_prompt_batch() : qwen3_prompt_batch(only(ARGS))
end
