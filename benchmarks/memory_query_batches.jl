# Run unchanged with --project=. or --project=/path/to/628665a.
# Replay the same 32 queries in every batch, without timing a model forward.
using LifeAI
using LinearAlgebra: BLAS
using Random: Xoshiro
using SHA: sha256
using Statistics: median

struct QueryBatchReplay
    vectors::Matrix{Float32}
end

function LifeAI.embed_texts(replay::QueryBatchReplay, texts; dimension, max_length, padding_side)
    @assert size(replay.vectors) == (dimension, length(texts))
    return (; embeddings=replay.vectors)
end

function measure_search(search, label)
    GC.gc()
    samples = [@timed search() for _ in 1:9]
    println(label, "  median_bytes=", Int(median(getproperty.(samples, :bytes))),
        "  median_ms=", round(1e3 * median(getproperty.(samples, :time)); digits=3))
end

function benchmark_memory_query_batches()
    rng = Xoshiro(812)
    dim, n, batch, repeats = 1024, 64, 32, 32
    text = "journal record"
    digest = bytes2hex(sha256(text))
    records = [
        AgentMemoryRecord("doc-$i", i, text, Dict("group" => string(i % 8)), digest)
        for i in 1:n
    ]
    store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
    index = build_agent_memory_index(store, randn(rng, Float32, dim, n))
    replay = QueryBatchReplay(randn(rng, Float32, dim, batch))
    queries = repeat(replay.vectors, 1, repeats)
    texts = repeat(["query $i" for i in 1:batch], repeats)
    options = (; top_k=1, metadata_filter=(; group="1"))
    by_vector() = retrieve_agent_memory(index, queries; options...)
    by_text() = search_agent_memory(
        replay, index, texts; options..., max_length=32, batch_size=batch,
    )
    signature(groups) = [(h.id, h.score) for h in only.(groups)]
    expected = signature(by_vector())
    @assert signature(by_text()) == expected
    @assert replay.vectors == queries[:, 1:batch]
    println("Julia ", VERSION, "  CPU=", Sys.CPU_NAME, "  BLAS threads=", BLAS.get_num_threads())
    println("documents=", n, "  dimension=", dim, "  queries=", length(texts),
        "  batch_size=", batch, "  hits_sha256=", bytes2hex(sha256(string(expected))))
    measure_search(by_vector, "vectors")
    measure_search(by_text, "text batches")
end

benchmark_memory_query_batches()
