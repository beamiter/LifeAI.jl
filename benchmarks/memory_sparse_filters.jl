# Compare --project=. and --project=/path/to/f4fcdb8 using the same script.
# Synthetic journal and queries, no model forward or file access.
using LifeAI
using LinearAlgebra: BLAS
using Random: Xoshiro, shuffle!
using SHA: sha256
using Statistics: median

function measure_filter(index, queries, metadata_filter)
    retrieve() = retrieve_agent_memory(index, queries; top_k=5, metadata_filter)
    hits = retrieve() # warm up and record exact Float32 results
    signature = [[(h.id, reinterpret(UInt32, h.score)) for h in group] for group in hits]
    GC.gc(false)
    samples = [@timed retrieve() for _ in 1:9]
    println((;
        dimension=size(queries, 1), queries=size(queries, 2), metadata_filter,
        median_us=round(1e6 * median(getproperty.(samples, :time)); digits=2),
        median_bytes=Int(median(getproperty.(samples, :bytes))),
        hits_sha256=bytes2hex(sha256(string(signature))),
    ))
end

function benchmark_memory_filters()
    rng = Xoshiro(456)
    n = 4096
    # Bucket b contains exactly 1/2^(b+1) of the records for b in 0:11.
    buckets = shuffle!(rng, trailing_zeros.(1:n))
    digest = bytes2hex(sha256("record"))
    records = [
        AgentMemoryRecord("row-$i", i, "record",
            Dict("bucket" => string(buckets[i]), "source" => "notes"), digest)
        for i in 1:n
    ]
    store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
    println("Julia ", VERSION, "  CPU=", Sys.CPU_NAME, "  BLAS threads=", BLAS.get_num_threads(),
        "  documents=", n, "  top_k=5  rounds=9")
    filters = (nothing, (; source="notes"), (; bucket="0"), (; bucket="3"),
        (; bucket="4"), (; bucket="7"), (; bucket="7", source="notes"), (; bucket="absent"))
    for dimension in (16, 64, 1024)
        index = build_agent_memory_index(store, randn(rng, Float32, dimension, n))
        for count in (1, 32)
            queries = randn(rng, Float32, dimension, count)
            for fields in filters
                measure_filter(index, queries, fields)
            end
        end
    end
end

benchmark_memory_filters()
