using JSON3

"""One frozen cross-request fact-recall task for the persistent-memory A/B/C."""
struct AgentMemoryTask
    id::String
    memory_id::String
    memory::String
    distractor_id::String
    distractor::String
    question::String
    expected::String
end

"""Versioned task fixture plus a checksum of its exact source bytes."""
struct AgentMemoryTaskSet
    tasks::Vector{AgentMemoryTask}
    source::Any
    sha256::String
end

const _AGENT_MEMORY_ANSWER_PATTERN = r"(?i)(?<![a-z0-9])([a-z]{5}-[0-9]{3})(?![a-z0-9])"

function _required_memory_task_string(entry, field::Symbol, task_id::AbstractString)
    value = get(entry, field, nothing)
    value isa AbstractString || throw(ArgumentError(
        "memory task $(repr(String(task_id))) field $(repr(String(field))) must be a string",
    ))
    output = String(value)
    isempty(strip(output)) && throw(ArgumentError(
        "memory task $(repr(String(task_id))) field $(repr(String(field))) must not be empty",
    ))
    return output
end

"""
    load_agent_memory_tasks(path)

Load the frozen Chapter 39 task set. Facts and matched distractors must have equal
UTF-8 byte length, while the expected answer must occur only in the relevant fact
and never leak into the question or distractor.
"""
function load_agent_memory_tasks(path::AbstractString)
    raw = read(path, String)
    payload = JSON3.read(raw)
    Set(Symbol(key) for key in keys(payload)) == Set((:schema_version, :source, :tasks)) ||
        throw(ArgumentError("memory task fixture fields do not match schema version 1"))
    version = get(payload, :schema_version, nothing)
    version isa Integer && !isa(version, Bool) || throw(ArgumentError(
        "memory task schema_version must be an integer",
    ))
    Int(version) == 1 || throw(ArgumentError(
        "unsupported memory task schema version $(repr(version))",
    ))
    tasks = AgentMemoryTask[]
    for entry in get(payload, :tasks, ())
        Set(Symbol(key) for key in keys(entry)) == Set((
            :id,
            :memory_id,
            :memory,
            :distractor_id,
            :distractor,
            :question,
            :expected,
        )) || throw(ArgumentError("memory task entry fields do not match schema version 1"))
        id = _required_memory_task_string(entry, :id, "<unknown>")
        _agent_memory_id(id)
        memory_id = _required_memory_task_string(entry, :memory_id, id)
        memory = _required_memory_task_string(entry, :memory, id)
        distractor_id = _required_memory_task_string(entry, :distractor_id, id)
        distractor = _required_memory_task_string(entry, :distractor, id)
        question = _required_memory_task_string(entry, :question, id)
        expected = lowercase(_required_memory_task_string(entry, :expected, id))
        _agent_memory_id(memory_id)
        _agent_memory_id(distractor_id)
        memory_id != distractor_id || throw(ArgumentError(
            "memory task $(repr(id)) reuses one ID for fact and distractor",
        ))
        occursin(r"^[a-z]{5}-[0-9]{3}$", expected) || throw(ArgumentError(
            "memory task $(repr(id)) expected answer must match word5-digits3",
        ))
        occursin(expected, lowercase(memory)) || throw(ArgumentError(
            "memory task $(repr(id)) relevant fact does not contain its answer",
        ))
        !occursin(expected, lowercase(question)) || throw(ArgumentError(
            "memory task $(repr(id)) leaks its answer in the question",
        ))
        !occursin(expected, lowercase(distractor)) || throw(ArgumentError(
            "memory task $(repr(id)) leaks its answer in the distractor",
        ))
        ncodeunits(memory) == ncodeunits(distractor) || throw(ArgumentError(
            "memory task $(repr(id)) fact and distractor byte lengths differ",
        ))
        push!(tasks, AgentMemoryTask(
            id,
            memory_id,
            memory,
            distractor_id,
            distractor,
            question,
            expected,
        ))
    end
    isempty(tasks) && throw(ArgumentError("memory task set is empty: $path"))
    task_ids = [task.id for task in tasks]
    length(unique(task_ids)) == length(task_ids) || throw(ArgumentError(
        "memory task ids are not unique",
    ))
    record_ids = vcat(
        [task.memory_id for task in tasks],
        [task.distractor_id for task in tasks],
    )
    length(unique(record_ids)) == length(record_ids) || throw(ArgumentError(
        "memory fact/distractor ids are not globally unique",
    ))
    return AgentMemoryTaskSet(
        tasks,
        get(payload, :source, nothing),
        _sha256_hex(raw),
    )
end

"""Seed a journal idempotently, rejecting an existing ID with changed bytes."""
function seed_agent_memory_tasks!(
    store::AgentMemoryStore,
    task_set::AgentMemoryTaskSet,
)
    for task in task_set.tasks
        for (id, text, role) in (
            (task.memory_id, task.memory, "relevant"),
            (task.distractor_id, task.distractor, "distractor"),
        )
            if haskey(store.by_id, id)
                existing = store.records[store.by_id[id]]
                existing.text == text || throw(ArgumentError(
                    "existing memory $(repr(id)) does not match the frozen task fixture",
                ))
                existing.metadata == Dict("task" => task.id, "role" => role) ||
                    throw(ArgumentError(
                        "existing memory $(repr(id)) metadata does not match the fixture",
                    ))
            else
                append_agent_memory!(
                    store,
                    text;
                    id,
                    metadata=(; task=task.id, role),
                )
            end
        end
    end
    return store
end

"""
Extract exactly one distinct `word5-digits3` code. Multiple different candidates
are ambiguous and therefore unparsed; repeating the same answer is accepted.
"""
function extract_agent_memory_answer(text::AbstractString)
    candidates = unique(
        lowercase(String(only(match.captures)))
        for match in eachmatch(_AGENT_MEMORY_ANSWER_PATTERN, text)
    )
    return length(candidates) == 1 ? only(candidates) : nothing
end

agent_memory_answer_matches(expected::AbstractString, extracted) =
    extracted !== nothing && lowercase(strip(String(expected))) == lowercase(strip(String(extracted)))

function _memory_retrieval_rank(ids, target)
    rank = 0
    for (i, value) in enumerate(ids)
        # Keep consuming and validating the row even after its first match.
        id = String(value)
        iszero(rank) && id == target && (rank = i)
    end
    return rank
end

function _memory_retrieval_cutoffs(cutoffs)
    cutoffs isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("cutoffs must be a nonempty vector or tuple"))
    _sampling_length(cutoffs, "cutoffs")
    grid = Int[_strict_host_int(k, "retrieval cutoff") for k in cutoffs]
    all(>(0), grid) && allunique(grid) ||
        throw(ArgumentError("cutoffs must be distinct positive integers"))
    return grid
end

function _memory_retrieval_profile(report, counts, grid)
    # A sparse first-hit histogram keeps memory independent of the largest
    # cutoff. Sum in rank order so that rearranging input rows is harmless.
    ranks = sort!(collect(keys(counts)))
    hits = [counts[r] for r in ranks]
    cumulative = cumsum(hits)
    reciprocal = cumsum(hits ./ ranks)
    mrr(i) = (iszero(i) ? 0.0 : reciprocal[i]) / report.total
    by_cutoff = map(grid) do k
        i = searchsortedlast(ranks, k)
        recalled = iszero(i) ? 0 : cumulative[i]
        (; k, recalled, recall_at_k=recalled / report.total, mean_reciprocal_rank=mrr(i))
    end
    return (; report..., mean_reciprocal_rank=mrr(length(ranks)), by_cutoff)
end

"""
    agent_memory_retrieval_report(task_set, rows; cutoffs=nothing)

Report top-1 accuracy and recall over the supplied ranked lists. Each frozen
task must have exactly one `(id=..., retrieved_ids=...)` row, in any order.
Rows and their candidate lists can be single-pass iterators.

Supply distinct positive integer `cutoffs` as a vector or tuple to also get
`mean_reciprocal_rank` over the supplied lists and a `by_cutoff` vector in
request order. Each entry reports `k`, `recalled`, `recall_at_k`, and
`mean_reciprocal_rank` for the first `k` positions. The first relevant ID
contributes its reciprocal one-based rank, or zero if absent from the prefix.
Repeated IDs occupy positions. All rates use all tasks, including empty lists.
"""
function agent_memory_retrieval_report(task_set::AgentMemoryTaskSet, rows; cutoffs=nothing)
    grid = isnothing(cutoffs) ? nothing : _memory_retrieval_cutoffs(cutoffs)
    counts = isnothing(grid) ? nothing : Dict{Int,Int}()
    total = length(task_set.tasks)
    pending = Dict(task.id => task.memory_id for task in task_set.tasks)
    length(pending) == total || throw(ArgumentError("memory task ids are not unique"))
    top1 = recalled = 0
    for row in rows
        id = String(row.id)
        target = pop!(pending, id, nothing)
        if isnothing(target)
            any(task -> task.id == id, task_set.tasks) && throw(ArgumentError(
                "duplicate retrieval row for task $(repr(id))",
            ))
            throw(ArgumentError("retrieval rows do not match the frozen memory task IDs"))
        end
        rank = _memory_retrieval_rank(row.retrieved_ids, target)
        iszero(rank) && continue
        top1 += rank == 1
        recalled += 1
        isnothing(counts) || (counts[rank] = get(counts, rank, 0) + 1)
    end
    isempty(pending) || throw(ArgumentError(
        "retrieval rows do not match the frozen memory task IDs",
    ))
    report = (;
        total,
        top1_correct=top1,
        top1_accuracy=top1 / total,
        recalled,
        recall_at_k=recalled / total,
    )
    return isnothing(grid) ? report : _memory_retrieval_profile(report, counts, grid)
end
