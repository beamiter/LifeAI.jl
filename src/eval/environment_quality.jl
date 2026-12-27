using JSON3

"""One frozen GridWorld task plus its independently checked shortest path length."""
struct GridWorldTask
    id::String
    spec::GridWorldSpec
    shortest_steps::Int
end

"""Versioned Chapter 40 task fixture and its exact source digest."""
struct GridWorldTaskSet
    tasks::Vector{GridWorldTask}
    source::Any
    coordinate_system::String
    sha256::String
end

function _gridworld_task_integer(entry, field::Symbol, id::AbstractString)
    value = get(entry, field, nothing)
    value isa Integer && !isa(value, Bool) || throw(ArgumentError(
        "GridWorld task $(repr(String(id))) field $(repr(String(field))) must be an integer",
    ))
    return Int(value)
end

function _gridworld_task_coordinate(entry, field::Symbol, id::AbstractString)
    value = get(entry, field, nothing)
    value isa AbstractVector || throw(ArgumentError(
        "GridWorld task $(repr(String(id))) field $(repr(String(field))) must be [x, y]",
    ))
    return _gridworld_coordinate(value, String(field))
end

"""
    load_gridworld_tasks(path)

Load the strict Chapter 40 fixture. Every declared shortest path is recomputed by
BFS, making task solvability an executable oracle rather than fixture metadata.
"""
function load_gridworld_tasks(path::AbstractString)
    raw = read(path, String)
    payload = JSON3.read(raw)
    Set(Symbol(key) for key in keys(payload)) == Set((
        :schema_version,
        :source,
        :coordinate_system,
        :tasks,
    )) || throw(ArgumentError("GridWorld task fixture fields do not match schema version 1"))
    version = get(payload, :schema_version, nothing)
    version isa Integer && !isa(version, Bool) || throw(ArgumentError(
        "GridWorld task schema_version must be an integer",
    ))
    Int(version) == AGENT_ENVIRONMENT_FORMAT_VERSION || throw(ArgumentError(
        "unsupported GridWorld task schema version $(repr(version))",
    ))
    coordinate_system = String(get(payload, :coordinate_system, ""))
    coordinate_system == "origin_top_left_x_east_y_south" || throw(ArgumentError(
        "unsupported GridWorld coordinate system $(repr(coordinate_system))",
    ))

    tasks = GridWorldTask[]
    for entry in get(payload, :tasks, ())
        Set(Symbol(key) for key in keys(entry)) == Set((
            :id,
            :width,
            :height,
            :start,
            :goal,
            :walls,
            :max_actions,
            :shortest_steps,
        )) || throw(ArgumentError("GridWorld task entry fields do not match schema version 1"))
        id_value = get(entry, :id, nothing)
        id_value isa AbstractString || throw(ArgumentError("GridWorld task id must be a string"))
        id = String(id_value)
        walls_value = get(entry, :walls, nothing)
        walls_value isa AbstractVector || throw(ArgumentError(
            "GridWorld task $(repr(id)) walls must be a list",
        ))
        spec = GridWorldSpec(;
            id,
            width=_gridworld_task_integer(entry, :width, id),
            height=_gridworld_task_integer(entry, :height, id),
            start=_gridworld_task_coordinate(entry, :start, id),
            goal=_gridworld_task_coordinate(entry, :goal, id),
            walls=[_gridworld_coordinate(wall, "wall") for wall in walls_value],
            max_actions=_gridworld_task_integer(entry, :max_actions, id),
        )
        shortest_steps = _gridworld_task_integer(entry, :shortest_steps, id)
        shortest_steps > 0 || throw(ArgumentError(
            "GridWorld task $(repr(id)) shortest_steps must be positive",
        ))
        oracle = gridworld_shortest_actions(spec)
        length(oracle) == shortest_steps || throw(ArgumentError(
            "GridWorld task $(repr(id)) declares shortest_steps=$shortest_steps, " *
            "but BFS found $(length(oracle))",
        ))
        shortest_steps <= spec.max_actions || throw(ArgumentError(
            "GridWorld task $(repr(id)) cannot fit its shortest path in max_actions",
        ))
        push!(tasks, GridWorldTask(id, spec, shortest_steps))
    end
    isempty(tasks) && throw(ArgumentError("GridWorld task set is empty: $path"))
    ids = [task.id for task in tasks]
    length(unique(ids)) == length(ids) || throw(ArgumentError(
        "GridWorld task ids are not unique",
    ))
    return GridWorldTaskSet(
        tasks,
        get(payload, :source, nothing),
        coordinate_system,
        _sha256_hex(raw),
    )
end

"""One task-level result derived only from terminal environment state."""
function gridworld_task_result(task::GridWorldTask, trace::AgentEnvironmentTrace)
    trace.task_id == task.id || throw(ArgumentError("task and trace IDs differ"))
    trace.spec_sha256 == task.spec.sha256 || throw(ArgumentError(
        "task and trace GridWorld specs differ",
    ))
    summary = agent_environment_summary(trace)
    return (;
        id=task.id,
        success=trace.success,
        terminal=trace.terminal,
        actions=summary.actions,
        invalid_actions=summary.invalid_actions,
        model_turns=summary.model_turns,
        tool_calls=summary.tool_calls,
        tool_failures=summary.tool_failures,
        shortest_steps=task.shortest_steps,
        excess_actions=trace.success ? summary.actions - task.shortest_steps : nothing,
        stop_reason=summary.stop_reason,
        final_state_sha256=trace.final_state_sha256,
    )
end

@inline function _gridworld_result_field(row, field::Symbol)
    hasproperty(row, field) || throw(ArgumentError(
        "GridWorld result row is missing $(repr(String(field)))",
    ))
    return getproperty(row, field)
end

function _gridworld_result_counts(row)
    id = String(_gridworld_result_field(row, :id))
    success = _gridworld_result_field(row, :success)
    terminal = _gridworld_result_field(row, :terminal)
    success isa Bool && terminal isa Bool || throw(ArgumentError(
        "GridWorld success/terminal fields must be booleans",
    ))
    success && !terminal && throw(ArgumentError(
        "GridWorld success cannot be non-terminal",
    ))
    actions = _gridworld_result_field(row, :actions)
    invalid = _gridworld_result_field(row, :invalid_actions)
    actions isa Integer && invalid isa Integer || throw(ArgumentError(
        "GridWorld action counts must be integers",
    ))
    actions >= 0 && invalid >= 0 || throw(ArgumentError(
        "GridWorld action counts must be non-negative",
    ))
    # Tool failures count as invalid even if they produced no transition.
    return id, success, terminal, Int(actions), Int(invalid)
end

function _gridworld_action_budgets(values, point_type=_GridWorldBudgetPoint)
    values isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("action_budgets must be a nonempty vector or tuple"))
    n = try
        Base.checked_length(values)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("action_budgets length exceeds the host integer range"))
    end
    n > 0 || throw(ArgumentError("action_budgets must not be empty"))
    n <= typemax(Int) ÷ sizeof(point_type) ||
        throw(ArgumentError("action_budgets result cannot fit in a host array"))
    budgets = Int[_strict_host_int(b, "action budget") for b in values]
    all(>=(0), budgets) && allunique(budgets) ||
        throw(ArgumentError("action budgets must be distinct nonnegative integers"))
    return budgets
end

const _GridWorldBudgetPoint = @NamedTuple{
    budget::Int, successes::Int, success_rate::Float64, wilson_lower::Float64,
    wilson_upper::Float64, actions::Int, mean_actions::Float64,
    mean_excess_actions::Union{Nothing,Float64},
}

function _gridworld_budget_curve(groups, budgets, total)
    lengths = sort!(collect(keys(groups)))
    points = Vector{_GridWorldBudgetPoint}(undef, length(budgets))
    next = 1
    finished = successes = spent = excess = 0
    for i in sortperm(budgets)
        budget = budgets[i]
        while next <= length(lengths) && lengths[next] <= budget
            steps = lengths[next]
            n, wins, extra = groups[steps]
            finished += n
            successes += wins
            spent += steps * n
            excess += extra
            next += 1
        end
        # Unfinished rows each spend the full budget. This clipped sum is
        # bounded by the already checked total, even at typemax(Int).
        actions = spent + (total - finished) * budget
        interval = wilson_interval(successes, total)
        points[i] = (; budget, successes, success_rate=interval.point,
                     wilson_lower=interval.lower, wilson_upper=interval.upper,
                     actions, mean_actions=actions / total,
                     mean_excess_actions=iszero(successes) ? nothing : excess / successes)
    end
    return points
end

"""
    gridworld_task_report(task_set, rows; action_budgets=nothing)

Task success, invalid actions and path efficiency over the frozen task IDs.
Each task requires exactly one result. Rows can be a single-pass iterator.

Pass a nonempty vector or tuple of distinct nonnegative integer action budgets
to also get `by_budget` in request order. At budget `b`, a recorded success
counts if it took at most `b` actions. Every task contributes
`min(actions, b)` to the action cost, including failures. The success rate
and its Wilson interval use all tasks. Mean excess uses only those that
succeeded within budget, or `nothing` if none did.

These are truncated observations of the supplied runs. A policy rerun with a
different budget may choose different actions. Tool failures without transitions
do not consume actions, and their timing cannot be inferred from summary rows.
"""
function gridworld_task_report(task_set::GridWorldTaskSet, rows; action_budgets=nothing)
    budgets = isnothing(action_budgets) ? nothing : _gridworld_action_budgets(action_budgets)
    groups = isnothing(budgets) ? nothing : Dict{Int,NTuple{3,Int}}()
    total = length(task_set.tasks)
    pending = Dict(task.id => task.shortest_steps for task in task_set.tasks)
    length(pending) == total || throw(ArgumentError("GridWorld task ids are not unique"))
    successes = terminal = invalid_actions = actions = excess = 0
    for row in rows
        # Replay also supplies heterogeneous vectors. Recover concrete fields
        # once per row so all dictionary lookups and reductions stay typed.
        values = _gridworld_result_counts(row)::Tuple{String,Bool,Bool,Int,Int}
        id, success, ended, steps, invalid = values
        shortest = pop!(pending, id, nothing)
        if isnothing(shortest)
            any(task -> task.id == id, task_set.tasks) && throw(ArgumentError(
                "duplicate GridWorld result for $(repr(id))",
            ))
            throw(ArgumentError("GridWorld results do not match the frozen task IDs"))
        end
        successes += success
        terminal += ended
        actions = Base.checked_add(actions, steps)
        invalid_actions = Base.checked_add(invalid_actions, invalid)
        extra = success ? steps - shortest : 0
        excess += extra
        if !isnothing(groups)
            n, wins, over = get(groups, steps, (0, 0, 0))
            groups[steps] = (n + 1, wins + success, over + extra)
        end
    end
    isempty(pending) || throw(ArgumentError("GridWorld results do not match the frozen task IDs"))
    interval = wilson_interval(successes, total)
    report = (;
        total,
        successes,
        success_rate=interval.point,
        wilson_lower=interval.lower,
        wilson_upper=interval.upper,
        terminal,
        actions,
        invalid_actions,
        mean_actions=actions / total,
        mean_excess_actions=iszero(successes) ? nothing : excess / successes,
    )
    isnothing(budgets) && return report
    return (; report..., by_budget=_gridworld_budget_curve(groups, budgets, total))
end

function _gridworld_pair_summary(total, baseline, variant, both)
    lost, gained = baseline - both, variant - both
    return _paired_summary(total, both, total - both - lost - gained, lost, gained)
end

function _gridworld_pair_curve(groups, budgets, summary)
    lengths = sort!(collect(keys(groups)))
    points = Vector{typeof((; budget=0, summary...))}(undef, length(budgets))
    next = 1
    baseline = variant = both = 0
    current = _gridworld_pair_summary(summary.paired, 0, 0, 0)
    for i in sortperm(budgets)
        budget = budgets[i]
        start = next
        while next <= length(lengths) && lengths[next] <= budget
            a, b, shared = groups[lengths[next]]
            baseline += a
            variant += b
            both += shared
            next += 1
        end
        # Reuse the exact test when consecutive budgets have the same outcomes.
        if next != start
            current = next > length(lengths) ? summary :
                _gridworld_pair_summary(summary.paired, baseline, variant, both)
        end
        points[i] = (; budget, current...)
    end
    return points
end

"""
    paired_comparison(task_set::GridWorldTaskSet, baseline, variant; action_budgets=nothing)

Compare GridWorld result rows from two runs of the frozen tasks. Both iterators
must contain each task ID exactly once, in any order. Rows have the same fields
as for [`gridworld_task_report`](@ref). A correct outcome is a recorded success.

`baseline_only` counts regressions and `variant_only` counts gains. The difference
is (gains - regressions) / paired. Pass distinct nonnegative integer budgets to
also get `by_budget` in request order. A success then counts only if its recorded
actions fit the budget. These are truncated observations, not reruns of the
policy. Each exact two-sided McNemar p-value is unadjusted for multiple testing.
"""
function paired_comparison(task_set::GridWorldTaskSet, baseline, variant; action_budgets=nothing)
    total = length(task_set.tasks)
    total > 0 || throw(ArgumentError("no paired GridWorld tasks"))
    budgets = if !isnothing(action_budgets)
        point_type = typeof((; budget=0, _gridworld_pair_summary(total, 0, 0, 0)...))
        _gridworld_action_budgets(action_budgets, point_type)
    end
    groups = isnothing(budgets) ? nothing : Dict{Int,NTuple{3,Int}}()
    # Missing means unobserved, nothing a failure, and an Int a success length.
    pending = Dict{String,Union{Missing,Nothing,Int}}(task.id => missing for task in task_set.tasks)
    length(pending) == total || throw(ArgumentError("GridWorld task ids are not unique"))
    for row in baseline
        id, success, _, steps, _ = _gridworld_result_counts(row)::Tuple{String,Bool,Bool,Int,Int}
        ismissing(get(pending, id, nothing)) || throw(ArgumentError(
            "unknown or duplicate GridWorld baseline id $(repr(id))",
        ))
        pending[id] = success ? steps : nothing
    end
    base_wins = variant_wins = both = 0
    for row in variant
        id, success, _, steps, _ = _gridworld_result_counts(row)::Tuple{String,Bool,Bool,Int,Int}
        prior = pop!(pending, id, missing)
        ismissing(prior) && throw(ArgumentError(
            "unknown, duplicate or unpaired GridWorld variant id $(repr(id))",
        ))
        base_wins += !isnothing(prior)
        variant_wins += success
        both += !isnothing(prior) && success
        if !isnothing(groups)
            # A pair becomes a joint success at the later of the two lengths.
            if !isnothing(prior)
                groups[prior] = get(groups, prior, (0, 0, 0)) .+ (1, 0, 0)
                if success
                    last = max(prior, steps)
                    groups[last] = get(groups, last, (0, 0, 0)) .+ (0, 0, 1)
                end
            end
            if success
                groups[steps] = get(groups, steps, (0, 0, 0)) .+ (0, 1, 0)
            end
        end
    end
    isempty(pending) || throw(ArgumentError("GridWorld results do not match the frozen task IDs"))
    summary = _gridworld_pair_summary(total, base_wins, variant_wins, both)
    isnothing(budgets) && return summary
    return (; summary..., by_budget=_gridworld_pair_curve(groups, budgets, summary))
end
