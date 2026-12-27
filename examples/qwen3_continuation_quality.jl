# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_quality.jl MODEL_DIR
using LifeAI

function quality_demo(bundle)
    cities = ["北京。", "东京。", "东京。", "巴黎。"]
    candidates = prepare_hf_candidates(bundle, cities)
    expanded = prepare_hf_candidates(bundle, [cities; "罗马。"])
    countries = ["法国", "日本", "中国", "意大利"]
    prompts = map(countries) do country
        messages = [(role="user", content=country * "的首都是哪座城市？只输出城市名并加句号。")]
        text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
        prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=expanded.longest)
    end

    reports = score_hf_continuations(prompts, candidates)
    # Japan's target points to the second Tokyo. Italy's answer is missing.
    targets = (4, 3, 1, nothing)
    # Only Italy needs rescoring after adding the missing city.
    italy = score_hf_continuations(last(prompts), expanded)
    @assert italy.results[1:length(cities)] == last(reports).results
    repaired = [reports[1:3]; italy]
    for temperature in (1.0, 2.0)
        before = evaluate_continuations(reports, targets; temperature)
        after = evaluate_continuations(repaired, (4, 3, 1, 5); temperature)
        @assert before.results[2].target_index == 2
        @assert before.results[4].nll === nothing
        @assert before.results[1:3] == after.results[1:3]
        @assert before.covered == 3 && after.covered == 4
        for (with_rome, q) in ((false, before), (true, after))
            println((; temperature, with_rome, q.count, q.covered, q.correct,
                     q.coverage, q.accuracy, q.covered_accuracy, q.mean_nll, q.mean_brier))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_quality.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=256)
    quality_demo(bundle)
end
