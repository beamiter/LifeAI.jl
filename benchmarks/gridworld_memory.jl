# Compare Julia checkouts with the same script and --project=/path/to/LifeAI.jl.
# Uses the recorded Chapter 42 events, synthetic vectors and a private temporary journal.
using LifeAI
using LinearAlgebra: BLAS
using Random: Xoshiro
using SHA: sha256
using Statistics: median

function benchmark_gridworld_memory(directory)
    root = joinpath(@__DIR__, "..")
    tasks = load_gridworld_tasks(joinpath(
        root, "test", "episodes", "episode08_environment_action_loop",
        "chapter40_deterministic_gridworld", "fixtures", "gridworld_tasks.json",
    )).tasks
    source = joinpath(
        root, "benchmark_results", "chapter42_qwen3_environment_memory", "environment-memory.jsonl",
    )
    path = joinpath(directory, "mixed.jsonl")
    cp(source, path)
    chmod(path, 0o600)
    events = load_agent_memory_store(path).records
    n = 10_000
    open(path, "a") do io
        text = "Ordinary journal entry"
        digest = bytes2hex(sha256(text))
        for i in (length(events) + 1):n
            record = AgentMemoryRecord("note-$i", i, text, Dict("source"=>"notes"), digest)
            println(io, LifeAI._agent_memory_record_json(record))
        end
    end
    store = load_agent_memory_store(path)
    vectors = randn(Xoshiro(42), Float32, 256, n)
    index = build_agent_memory_index(store, vectors)
    spec = first(tasks).spec
    query = gridworld_memory_query(observe_agent_environment(GridWorldEnvironment(spec)))
    # The raw nearest neighbour belongs to a different task.
    vector = vectors[:, 2]
    lookup() = retrieve_gridworld_memory_context(index, spec, query, vector; top_k=1)
    context = lookup()
    @assert only(retrieve_agent_memory(index, vector; top_k=1)).id == events[2].id
    @assert only(context.hits).id == first(events).id
    @assert context.rendered == select_gridworld_memory_context(
        index, spec, query, [first(events).id],
    ).rendered
    validate_agent_memory_context(context; store)

    GC.gc()
    samples = [@timed lookup() for _ in 1:9]
    println("Julia ", VERSION, "  CPU=", Sys.CPU_NAME, "  BLAS threads=", BLAS.get_num_threads())
    println("documents=", n, "  events=", length(events), "  score=", only(context.hits).score,
        "  rendered_sha256=", context.rendered_sha256)
    println("median_ms=", round(1e3 * median(getproperty.(samples, :time)); digits=3),
        "  median_bytes=", Int(median(getproperty.(samples, :bytes))))
end

mktempdir(benchmark_gridworld_memory)
