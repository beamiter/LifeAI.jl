# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_distribution.jl MODEL_DIR
using LifeAI

function distribution_demo(bundle)
    # Tokyo occurs twice. Rome is deliberately missing from the last question.
    cities = ["北京。", "东京。", "东京。", "巴黎。"]
    countries = ["法国", "日本", "中国", "意大利"]
    answers = prepare_hf_candidates(bundle, cities)
    expanded = [cities; "罗马。"]
    with_rome = prepare_hf_candidates(bundle, expanded)
    prompts = map(countries) do country
        messages = [(role="user", content=country * "的首都是哪座城市？只输出城市名并加句号。")]
        text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
        prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=with_rome.longest)
    end

    reports = score_hf_continuations(prompts, answers)
    # Both temperatures reuse the same scores. No additional decoding is needed.
    for temperature in (1.0, 2.0)
        distributions = continuation_distribution(reports; temperature)
        for (country, report, d) in zip(countries, reports, distributions)
            @assert d.indices == [1, 2, 4]
            @assert d.best_index == report.best_index
            @assert sum(d.probabilities) ≈ 1
            @assert d.probabilities ≈ exp.(d.logprobs)
            println((; country, temperature, choices=cities[d.indices],
                     d.probabilities, d.entropy, d.best_index, answer=cities[d.best_index]))
        end
    end

    # Adding Rome changes the denominator, even though the original scores
    # for Italy are unchanged. A high relative weight can still be wrong.
    complete = score_hf_continuations(last(prompts), with_rome)
    @assert complete.results[1:length(cities)] == last(reports).results
    d = continuation_distribution(complete)
    println((; country=last(countries), d.temperature, choices=expanded[d.indices],
             d.probabilities, d.entropy, d.best_index, answer=expanded[d.best_index]))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_distribution.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=256)
    distribution_demo(bundle)
end
