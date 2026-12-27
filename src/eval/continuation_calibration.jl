function _continuation_temperature_grid(temperatures)
    temperatures isa Union{AbstractVector,Tuple} || throw(ArgumentError(
        "temperatures must be a nonempty vector or tuple"))
    n = _sampling_length(temperatures, "temperatures")
    grid = [_continuation_temperature(temperatures[begin + i]) for i in 0:(n - 1)]
    allunique(grid) || throw(ArgumentError("temperatures must be distinct at Float64 precision"))
    return grid
end

function _continuation_calibration_items(reports, targets, n)
    # Keep one flat score array in question order instead of retaining a
    # separate allocation for each small multiple-choice report.
    items = @NamedTuple{question::Int, stop::Int, winner::Int, slot::Int}[]
    packed = Float64[]
    # Do not read arbitrary vectors twice just for a capacity estimate.
    expected = targets isa Vector{<:Union{Nothing,Integer}} ? count(!isnothing, targets) : 0
    sizehint!(items, expected)
    indices, scores = Int[], Float64[]
    for i in 0:(n - 1)
        report, target = reports[begin + i], targets[begin + i]
        # Validate every report, even when the correct answer is absent.
        (; winner) = _continuation_scores!(indices, scores, report)
        isnothing(target) && continue
        slot = _continuation_target_slot(report.results, indices, target)
        # Bound the hint when a large first question precedes short rows.
        isempty(items) && sizehint!(packed, expected * min(length(scores), 8))
        append!(packed, scores)
        push!(items, (; question=i + 1, stop=length(packed), winner, slot))
    end
    isempty(items) && throw(ArgumentError("calibration requires at least one covered target"))
    return items, packed
end

"""
    fit_continuation_temperature(reports, targets;
        temperatures=(0.5, 1.0, 2.0, 4.0), metric=:nll)

Choose a temperature on a calibration set by minimizing mean negative log
likelihood (`:nll`) or mean multiclass Brier score (`:brier`). Use a separate
evaluation set to measure performance at the selected temperature.

Pass the same complete reports and one-based targets as for
[`evaluate_continuations`](@ref), including a single report and target.
Every report is checked. A target of `nothing` excludes the question from
both losses. At least one answer must be covered. Supply a nonempty vector
or tuple of positive finite temperatures, distinct after Float64 conversion.

Return `temperature`, `metric`, question `count`, `covered` count and a
`trials` vector in grid order. Each trial contains `temperature`, `mean_nll`
and `mean_brier`. Ties favor the first temperature supplied. The selected
metric must be finite for at least one trial.
"""
function fit_continuation_temperature(reports, targets;
                                      temperatures=(0.5, 1.0, 2.0, 4.0), metric=:nll)
    metric === :nll || metric === :brier || throw(ArgumentError("metric must be :nll or :brier"))
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    n = _continuation_evaluation_length(reports, targets)
    grid = _continuation_temperature_grid(temperatures)
    items, packed = _continuation_calibration_items(reports, targets, n)
    covered = length(items)

    # Keep missing questions at zero in their original positions so the
    # reduction order matches evaluation. Reuse one buffer across the grid.
    losses = fill((; nll=0.0, brier=0.0), n)
    probabilities, logprobs = Float64[], Float64[]
    trials = map(grid) do temperature
        start = 1
        for (; question, stop, winner, slot) in items
            scores = view(packed, start:stop)
            start = stop + 1
            resize!(probabilities, length(scores))
            resize!(logprobs, length(scores))
            _normalize_continuations!(probabilities, logprobs, scores, winner, temperature)
            losses[question] = _continuation_losses(probabilities, logprobs, slot)
        end
        means = _continuation_mean_losses(losses, covered)
        (; temperature, means...)
    end
    value(trial) = metric === :nll ? trial.mean_nll : trial.mean_brier
    best = argmin(value, trials)
    isfinite(value(best)) || throw(ArgumentError("no temperature has a finite $metric loss"))
    return (; best.temperature, metric, count=n, covered, trials)
end
