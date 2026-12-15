# Run this script against either checkout using --project=/path/to/LifeAI.jl.
# No model weights, GPU or user journal required.
using LifeAI
using LinearAlgebra: BLAS
using Random: Xoshiro
using SHA: sha256
using Statistics: median

include(joinpath(@__DIR__, "..", "test", "support", "qwen3_tokenizer_fixture.jl"))

function measure(f, label; samples=9)
    f() # Compile and warm the same input before sampling.
    GC.gc()
    times = Float64[]
    allocations = Int[]
    for _ in 1:samples
        result = @timed f()
        push!(times, result.time)
        push!(allocations, result.bytes)
    end
    println(label, "  median_ms=", round(1e3 * median(times); digits=3),
        "  median_bytes=", Int(median(allocations)))
end

function benchmark_cpu(directory)
    println("Julia ", VERSION, "  CPU=", Sys.CPU_NAME,
        "  BLAS threads=", BLAS.get_num_threads())
    tokenizer = LifeAI.load_hf_qwen3_tokenizer(write_qwen3_tokenizer_fixture(directory))
    prompt = repeat("<|im_start|>user\nhi hi 你好!\n<|im_end|>\n" *
        "<|im_start|>assistant\n<think>LifeAI.jl</think>\n你好, hi!<|im_end|>\n", 32)
    measure("encode (32 repeated turns)") do
        LifeAI.encode(tokenizer, prompt)
    end

    logits = randn(Xoshiro(505), Float32, 151_936)
    measure("sampling distribution (151936 tokens, k=40, p=0.9)") do
        LifeAI._sampling_distribution(logits; temperature=0.8f0, top_k=40, top_p=0.9f0)
    end

    rng = Xoshiro(393)
    values = randn(rng, Float32, 256, 10_000)
    memory = Qwen3SemanticMemory(string.(axes(values, 2)), values)
    queries = randn(rng, Float32, 256, 8)
    independent() = [retrieve_qwen3_semantic_memory(memory, q; top_k=5) for q in eachcol(queries)]
    measure(independent, "8 single searches (10000 documents, 256 dimensions, k=5)")
    if applicable(retrieve_qwen3_semantic_memory, memory, queries)
        batched() = retrieve_qwen3_semantic_memory(memory, queries; top_k=5)
        @assert batched() == independent()
        measure(batched, "8 queries in one call")
    end

    hidden = randn(rng, Float32, 16, 1024, 32)
    mask = trues(1024, 32)
    measure("last-token pooling (1024 tokens, 32 sequences)") do
        qwen3_last_token_pool(hidden, mask)
    end

    path = joinpath(directory, "journal.jsonl")
    text = "记录1234567890×"^6
    digest = bytes2hex(sha256(text))
    metadata = Dict("a" => "hello\nworld", "b" => "笔记")
    open(path, "w") do io
        for i in 1:4000
            record = LifeAI.AgentMemoryRecord("rec-$i", i, text, metadata, digest)
            println(io, LifeAI._agent_memory_record_json(record))
        end
    end
    chmod(path, 0o600)
    store = load_agent_memory_store(path)
    @assert agent_memory_fingerprint(store) == bytes2hex(sha256(read(path)))
    measure(() -> load_agent_memory_store(path), "load 4000 journal records"; samples=5)
    measure(() -> agent_memory_fingerprint(store), "fingerprint 4000 journal records")
end

mktempdir(benchmark_cpu)
