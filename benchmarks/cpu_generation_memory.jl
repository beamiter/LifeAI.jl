# Run this script against either checkout using --project=/path/to/LifeAI.jl.
# No model weights, GPU or user journal required.
using LifeAI
using JSON3
using LinearAlgebra: BLAS
using Random: Xoshiro
using SHA: sha256
using Statistics: median

include(joinpath(@__DIR__, "..", "test", "support", "qwen3_tokenizer_fixture.jl"))

include(joinpath(@__DIR__, "..", "test", "support", "gpt2_byte_fixture.jl"))
include(joinpath(@__DIR__, "..", "test", "flint_tokenizer_fixture.jl"))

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

function benchmark_data()
    corpus = repeat("hi🐕，宇宙\n共创科学", 50_000)
    measure(() -> split_text_stream(corpus), "split Unicode text (550000 characters)")
    docs = [TextDocument("doc-$i", "abc"; source_id="x", license="s") for i in 1:2048]
    measure(() -> split_documents(docs), "deterministic split (2048 documents)")

    ids = [collect(1:16_384) for _ in 1:8]
    lengths = [ones(Int, length(doc)) for doc in ids]
    build() = DocumentDatasetLoader(ids; seq_len=512, batch_size=32, stride=1, byte_lengths=lengths)
    loader = build()
    @assert target_byte_count(loader) == 126_976 * 512
    measure(build, "build overlapping windows (126976 samples)")
    measure(() -> target_byte_count(loader), "target byte count (stride 1)")
end

function benchmark_tokenizers(directory)
    gpt2 = _gpt2_byte_fixture()
    chat = repeat("user\nhi hi 你好!\n<|endoftext|>\nassistant\n" *
        "<think>LifeAI.jl</think>\n你好, hi!<|endoftext|>\n", 32)
    measure(() -> LifeAI.encode(gpt2, chat), "GPT-2 (32 repeated turns)")

    _write_flint_test_tokenizer(directory)
    flint = LifeAI.load_hf_flint_tokenizer(directory)
    ripple = LifeAI.load_hf_ripple_tokenizer(joinpath(@__DIR__, "..", "test", "ripple", "fixtures"))
    text = repeat("<|user|>hi 中 hi 文123abc, e\u0301!🐈<|assistant|>你好 hi", 64)
    measure(() -> LifeAI.encode(flint, text), "Flint (64 repeated turns)")
    measure(() -> LifeAI.encode(ripple, text), "Ripple (64 repeated turns)")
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

    benchmark_tokenizers(mkdir(joinpath(directory, "flint")))
    benchmark_data()

    logits = randn(Xoshiro(505), Float32, 151_936)
    step = reshape(logits, :, 1, 1)
    measure(() -> LifeAI._hf_greedy_choice(step, identity, false), "greedy choice (151936 tokens)")
    sample_rng = Xoshiro(42)
    measure("sampled choice (151936 tokens, k=40, p=0.9)") do
        LifeAI._hf_sample_choice(step, identity, sample_rng; temperature=0.8f0,
            top_k=40, top_p=0.9f0, sample_uniform=0.25)
    end
    measure("sampling distribution (151936 tokens, k=40, p=0.9)") do
        LifeAI._sampling_distribution(logits; temperature=0.8f0, top_k=40, top_p=0.9f0)
    end

    rng = Xoshiro(393)
    values = randn(rng, Float32, 256, 10_000)
    texts = string.(axes(values, 2))
    measure(() -> Qwen3SemanticMemory(texts, values), "index 10000 documents (256 dimensions)")
    memory = Qwen3SemanticMemory(texts, values)
    queries = randn(rng, Float32, 256, 8)
    independent() = [retrieve_qwen3_semantic_memory(memory, q; top_k=5) for q in eachcol(queries)]
    measure(independent, "8 single searches (10000 documents, 256 dimensions, k=5)")
    if applicable(retrieve_qwen3_semantic_memory, memory, queries)
        batched() = retrieve_qwen3_semantic_memory(memory, queries; top_k=5)
        @assert batched() == independent()
        measure(batched, "8 queries in one call (k=5)")
        wide() = retrieve_qwen3_semantic_memory(memory, queries; top_k=64)
        @assert wide() == [
            retrieve_qwen3_semantic_memory(memory, q; top_k=64) for q in eachcol(queries)
        ]
        measure(wide, "8 queries in one call (k=64)")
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
