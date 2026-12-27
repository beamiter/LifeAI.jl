# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_calibration.jl MODEL_DIR
using LifeAI

function mmlu_candidate_scorer(bundle)
    options = [" A", " B", " C", " D"]
    labels = prepare_hf_candidates(bundle, options)
    function score(item)
        prompt = mmlu_loglikelihood_prompt(item)
        prefix = encode(bundle.tokenizer, prompt; add_special_tokens=false)
        for (text, ids) in zip(options, labels)
            @assert encode(bundle.tokenizer, prompt * text; add_special_tokens=false) == [prefix; ids]
        end
        # Release the prompt cache after each question. Only keep its report.
        return score_hf_continuations(bundle, prefix, labels; cache=:static)
    end
    return score
end

function mmlu_grouped_reports(bundle, group_count)
    path = joinpath(@__DIR__, "..", "test", "episodes", "episode07_agent_closed_loop",
                    "chapter37_qwen3_task_quality", "fixtures", "eval_tasks.json")
    question_number(item) = parse(Int, last(split(item.id, '/')))
    numbers = 0:(group_count - 1)
    items = filter(i -> question_number(i) in numbers, load_eval_tasks(path).mmlu)
    groups = question_number.(items)
    @assert all(g -> count(==(g), groups) == 8, numbers)
    reports = map(mmlu_candidate_scorer(bundle), items)
    targets = [i.answer_index + 1 for i in items]
    return (; items, groups, reports, targets)
end

mmlu_three_groups(bundle) = mmlu_grouped_reports(bundle, 3)

function mmlu_calibration_reports(bundle)
    path = joinpath(@__DIR__, "..", "test", "episodes", "episode07_agent_closed_loop",
                    "chapter37_qwen3_task_quality", "fixtures", "eval_tasks.json")
    items = load_eval_tasks(path).mmlu
    # A fixed pair per subject for a small CPU example. Choose the split
    # before scoring, without looking at the labels or model predictions.
    calibration = filter(item -> endswith(item.id, "/0"), items)
    held_out = filter(item -> endswith(item.id, "/1"), items)
    @assert length(calibration) == length(held_out) == 8
    score = mmlu_candidate_scorer(bundle)
    target_indices(group) = [item.answer_index + 1 for item in group]
    return (; calibration_reports=map(score, calibration), calibration_targets=target_indices(calibration),
            reports=map(score, held_out), targets=target_indices(held_out),
            calibration_subjects=[x.subject for x in calibration], subjects=[x.subject for x in held_out])
end

function calibration_demo(bundle)
    (; calibration_reports, calibration_targets, reports, targets) = mmlu_calibration_reports(bundle)
    fit = fit_continuation_temperature(calibration_reports, calibration_targets)
    println((; fit.temperature, fit.trials))
    for temperature in (1.0, fit.temperature)
        q = evaluate_continuations(reports, targets; temperature)
        println((; temperature, q.count, q.correct, q.accuracy, q.mean_nll, q.mean_brier))
    end
    return (; fit, reports)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_calibration.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    calibration_demo(bundle)
end
