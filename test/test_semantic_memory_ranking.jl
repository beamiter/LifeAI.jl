import LifeAI
using Test
using Random
using LinearAlgebra
using LifeAI: Qwen3SemanticMemory, retrieve_qwen3_semantic_memory

@testset "Semantic memory partial ranking" begin
    rng = Xoshiro(78)
    values = randn(rng, Float32, 16, 256)
    memory = Qwen3SemanticMemory(["document-$i" for i in 1:256], values)
    query = randn(rng, Float32, 16)
    normalized = query / norm(query)
    scores = vec(transpose(normalized) * memory.embeddings)
    expected = sortperm(eachindex(scores); by=i -> (-scores[i], i))
    for k in (1, 5, 256)
        actual = retrieve_qwen3_semantic_memory(memory, query; top_k=k)
        @test [result.index for result in actual] == expected[1:k]
        @test [result.rank for result in actual] == collect(1:k)
    end
    tied = Qwen3SemanticMemory(["first", "second", "third"], ones(Float32, 2, 3))
    @test [result.index for result in retrieve_qwen3_semantic_memory(
        tied, Float32[1, 1]; top_k=2,
    )] == [1, 2]
end

@testset "Batched semantic search matches independent exact queries" begin
    rng = Xoshiro(392)
    documents = randn(rng, Float32, 64, 257)
    # Exercise repeated ties on both sides of the small-k ranking path.
    documents[:, 2:24] .= documents[:, 1]
    texts = ["document-$i" for i in axes(documents, 2)]
    memory = Qwen3SemanticMemory(texts, documents, (Dict("id" => i) for i in 1:257))
    queries = hcat(documents[:, 1], randn(rng, Float32, 64, 3), documents[:, 1])
    snapshot = copy(queries)
    normalized = memory.embeddings
    for k in (1, 5, 16, 17, 64, 129, 257)
        batches = retrieve_qwen3_semantic_memory(memory, queries; top_k=big(k))
        @test length(batches) == size(queries, 2)
        for (query, hits) in zip(eachcol(queries), batches)
            scores = vec(transpose(reshape(query / norm(query), :, 1)) * normalized)
            expected = sortperm(scores; by = -)[1:k]
            @test [hit.index for hit in hits] == expected
            @test [hit.score for hit in hits] == scores[expected]
            @test [hit.metadata["id"] for hit in hits] == expected
            @test hits == retrieve_qwen3_semantic_memory(memory, query; top_k=k)
        end
        batches[1][1].metadata["id"] = -1
        @test batches[end][1].metadata["id"] == 1
        @test memory.metadata[1]["id"] == 1
    end
    @test queries == snapshot
    @test retrieve_qwen3_semantic_memory(memory, view(queries, :, 1:1)) ==
        [retrieve_qwen3_semantic_memory(memory, queries[:, 1])]
    @test_throws DimensionMismatch retrieve_qwen3_semantic_memory(memory, zeros(63, 2))
    @test_throws ArgumentError retrieve_qwen3_semantic_memory(memory, zeros(64, 0))
    for invalid in (true, 0, 258, big(typemax(Int)) + 1)
        @test_throws ArgumentError retrieve_qwen3_semantic_memory(memory, queries; top_k=invalid)
    end
    for invalid in (0.0f0, Inf32, NaN32)
        bad = copy(queries)
        bad[:, end] .= invalid
        @test_throws ArgumentError retrieve_qwen3_semantic_memory(memory, bad)
        @test isequal(bad[:, end], fill(invalid, size(bad, 1)))
    end
end

@testset "Semantic retrieval filters before copying hit metadata" begin
    # The two (3,4) documents tie at a nontrivial Float32 boundary.
    memory = Qwen3SemanticMemory(
        ["unit", "second", "third", "opposite"],
        Float32[1 3 3 -1; 0 4 4 0],
        [Dict("id" => i) for i in 1:4],
    )
    query = Float32[1, 0]
    unfiltered = retrieve_qwen3_semantic_memory(memory, query; top_k=4)
    hits(cutoff) = retrieve_qwen3_semantic_memory(memory, query; top_k=4, min_score=cutoff)
    @test hits(nothing) == hits(-1) == unfiltered
    @test hits(1) == unfiltered[1:1]
    cutoff = unfiltered[2].score
    @test hits(cutoff) == unfiltered[1:3]
    @test hits(nextfloat(Float64(cutoff))) == unfiltered[1:1]
    @test [h.index for h in hits(0)] == [1, 2, 3]
    @test [h.rank for h in hits(0)] == [1, 2, 3]
    @test retrieve_qwen3_semantic_memory(memory, query; top_k=2, min_score=cutoff) ==
        unfiltered[1:2]
    for invalid in (true, false, missing, "0.5", 1im, NaN, Inf, -Inf,
                    prevfloat(-1.0), nextfloat(1.0))
        @test_throws ArgumentError hits(invalid)
    end

    # Exercise the larger ranking buffer, including an empty middle column.
    many = Qwen3SemanticMemory(string.(1:40), repeat(Float32[1 0; 0 1], 1, 20))
    columns = Float32[1 -1 0; 0 -1 1]
    groups = retrieve_qwen3_semantic_memory(many, columns; top_k=24, min_score=1)
    @test length(groups) == 3
    @test [h.index for h in groups[1]] == collect(1:2:39)
    @test isempty(groups[2])
    @test [h.index for h in groups[3]] == collect(2:2:40)

    payload = zeros(UInt8, 1 << 20)
    large = Qwen3SemanticMemory(["yes", "no"], Float32[1 0; 0 1], Any[nothing, payload])
    filtered() = retrieve_qwen3_semantic_memory(large, query; top_k=2, min_score=1)
    @test only(filtered()).text == "yes"
    @test (@allocated filtered()) < sizeof(payload) ÷ 2
end

@testset "Semantic ranking preserves ties and signed-zero order" begin
    rng = Xoshiro(41)
    for n in (1, 8, 16, 17, 33, 34, 35, 257)
        for scores in (rand(rng, Float32[-1, -0.0, 0.0, 1], n), Float32.(1:n),
                       Float32.(n:-1:1), ones(Float32, n))
            order = sortperm(scores; by = -)
            for k in union(1:min(n, 17), [n ÷ 2 + 1, n])
                @test LifeAI._stable_topk_order(scores, k) == order[1:k]
            end
        end
    end
end

@testset "Semantic ranking scratch is bounded by top_k" begin
    # A document-sized permutation would cost 512 KiB per query on 64-bit Julia.
    scores = randn(Xoshiro(94), Float32, 65_536)
    expected = sortperm(scores; by = -)
    for k in (17, 64, 257)
        @test LifeAI._stable_topk_order(scores, k) == expected[1:k]
        bytes = @allocated LifeAI._stable_topk_order(scores, k)
        @test bytes < sizeof(Int) * 2k + 4096
    end
end

@testset "Index normalization keeps one owned Float32 matrix" begin
    values = randn(Xoshiro(603), Float32, 512, 1024)
    texts = string.(axes(values, 2))
    expected = copy(values)
    for column in eachcol(expected)
        column ./= norm(column)
    end
    memory = Qwen3SemanticMemory(texts, values)
    # Allow room for the text and metadata snapshots, but not a second
    # matrix's worth of temporary copies when normalizing each column.
    bytes = @allocated Qwen3SemanticMemory(texts, values)
    @test bytes < sizeof(values) + sizeof(values) ÷ 2
    fill!(values, 0f0)
    texts[1] = "rewritten"
    @test memory.embeddings == expected
    @test memory.texts[1] == "1"
end

@testset "Host retrieval reuses a single normalization column" begin
    rng = Xoshiro(971)
    queries = randn(rng, Float32, 1024, 512)
    memory = Qwen3SemanticMemory(["a", "b"], randn(rng, Float32, 1024, 2))
    filtered() = retrieve_qwen3_semantic_memory(memory, queries; top_k=1, min_score=1)
    @test all(isempty, filtered())
    @test_throws DimensionMismatch retrieve_qwen3_semantic_memory(memory, zeros(1023, 2))
    # Even with no retained hits the old search copied all 2 MiB of queries.
    @test (@allocated filtered()) < sizeof(queries) ÷ 2
    backing = randn(rng, Float64, 2048, 4)
    strided = view(backing, 1:2:2048, 1:2:4)
    snapshot = copy(strided)
    @test retrieve_qwen3_semantic_memory(memory, strided; top_k=2) ==
        [retrieve_qwen3_semantic_memory(memory, query; top_k=2) for query in eachcol(snapshot)]
    @test strided == snapshot
end
