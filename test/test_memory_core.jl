using Test
using SHA
using Random: Xoshiro

if isdefined(@__MODULE__, :LifeAI)
    using .LifeAI:
        AgentMemoryRecord,
        AgentMemoryStore,
        MAX_AGENT_MEMORY_JOURNAL_BYTES,
        MAX_AGENT_MEMORY_METADATA_ENTRIES,
        MAX_AGENT_MEMORY_METADATA_KEY_BYTES,
        MAX_AGENT_MEMORY_METADATA_VALUE_BYTES,
        MAX_AGENT_MEMORY_RECORD_BYTES,
        MAX_AGENT_MEMORY_TEXT_BYTES,
        _agent_memory_record,
        _agent_memory_record_json,
        agent_memory_fingerprint,
        append_agent_memory!,
        load_agent_memory_store
    _memory_test_hash(value) = LifeAI._sha256_hex(value)
else
    using JSON3
    struct Qwen3SemanticMemory end
    _sha256_hex(value::AbstractString) = bytes2hex(SHA.sha256(value))
    include(joinpath(@__DIR__, "..", "src", "agent", "memory.jl"))
    _memory_test_hash(value) = _sha256_hex(value)
end

function _memory_test_row(; sequence=1, text="record")
    return Dict{String,Any}(
        "schema_version" => 1,
        "id" => "record-1",
        "sequence" => sequence,
        "text" => text,
        "text_sha256" => _memory_test_hash(text),
        "metadata" => Any[],
    )
end

@testset "memory journal block boundaries and canonical digest" begin
    mktempdir() do directory
        path = joinpath(directory, "mixed.jsonl")
        store = load_agent_memory_store(path; create=true)
        @test agent_memory_fingerprint(store) == _memory_test_hash("")
        records = [
            AgentMemoryRecord("fact-$i", i, text, Dict("z" => "\n", "a" => "文"),
                _memory_test_hash(text))
            for (i, text) in enumerate(("first", "记忆"^30_000, "last"))
        ]
        lines = _agent_memory_record_json.(records)
        canonical = join(lines, "\n") * "\n"
        # Split the first CRLF and a UTF-8 codepoint across consecutive 64 KiB reads.
        first_padding = 64 * 1024 - 1 - ncodeunits(lines[1])
        first_unicode = first(findfirst("记", lines[2]))
        second_padding = 64 * 1024 - 1 - first_unicode
        write(path, " "^first_padding * lines[1] * "\r\n" *
            " "^second_padding * lines[2] * "\n" * lines[3] * "\r\n")
        chmod(path, 0o600)
        loaded = load_agent_memory_store(path)
        @test _agent_memory_record_json.(loaded.records) == lines
        @test agent_memory_fingerprint(loaded) == _memory_test_hash(canonical)
        loaded.records[1].metadata["z"] = "changed"
        @test agent_memory_fingerprint(loaded) != _memory_test_hash(canonical)
    end
end

if isdefined(@__MODULE__, :LifeAI)
    struct _MemoryEmbeddingFixture
        batches::Vector{Vector{String}}
    end

    function LifeAI.embed_texts(
        bundle::_MemoryEmbeddingFixture, texts; dimension, max_length, padding_side,
    )
        @test (dimension, max_length, padding_side) == (2, 32, :left)
        push!(bundle.batches, collect(texts))
        embeddings = Matrix{Float32}(undef, 2, length(texts))
        for (column, text) in enumerate(texts)
            embeddings[1, column] = !endswith(text, "beta")
            embeddings[2, column] = !endswith(text, "alpha")
        end
        return (; embeddings)
    end

    @testset "query batches preserve mixed metadata and the short final batch" begin
        fixture = _MemoryEmbeddingFixture(Vector{String}[])
        memory = LifeAI.Qwen3SemanticMemory(
            ["alpha", "beta"], Float32[1 0; 0 1], Any["first", Dict("id" => 2)],
        )
        queries = ["alpha", "alpha", "beta", "beta", "alpha"]
        groups = LifeAI.search_qwen3_semantic_memory(
            fixture, memory, queries; top_k=1, batch_size=2, max_length=32,
        )
        @test length.(fixture.batches) == [2, 2, 1]
        @test [only(group).text for group in groups] == queries
        @test only(groups[1]).metadata == "first"
        @test only(groups[3]).metadata == Dict("id" => 2)
        only(groups[3]).metadata["id"] = 3
        @test only(groups[4]).metadata["id"] == 2
    end

    @testset "agent memory batched indexing, retrieval and text search" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            for text in ["alpha", "beta", "gamma"]
                append_agent_memory!(store, text; id="id-$text", metadata=(; source=text))
            end
            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            index = LifeAI.build_agent_memory_index(
                fixture, store; dimension=2, max_length=32, batch_size=2,
            )
            @test fixture.batches == [["alpha", "beta"], ["gamma"]]
            @test index.store_sha256 == agent_memory_fingerprint(store)
            queries = Float32[0 1 0; 1 0 1]
            batched = LifeAI.retrieve_agent_memory(index, queries; top_k=2)
            @test [first(hits).id for hits in batched] == ["id-beta", "id-alpha", "id-beta"]
            describe(hits) = [
                (h.rank, h.id, h.sequence, h.text, h.score, h.metadata) for h in hits
            ]
            for (hits, query) in zip(batched, eachcol(queries))
                single = LifeAI.retrieve_agent_memory(index, query; top_k=2)
                @test describe(hits) == describe(single)
            end
            empty!(fixture.batches)
            for k in (true, 0, 4)
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "beta"; max_length=32, top_k=k,
                )
            end
            @test isempty(fixture.batches)
            texts = ["beta", "alpha", "beta"]
            searched = LifeAI.search_agent_memory(
                fixture, index, texts; instruction="find", top_k=2, max_length=32, batch_size=2,
            )
            @test searched isa Vector{Vector{LifeAI.AgentMemoryHit}}
            formatted = ["Instruct: find\nQuery:$text" for text in texts]
            @test fixture.batches == [formatted[1:2], formatted[3:3]]
            @test describe.(searched) == describe.(batched)
            single = LifeAI.search_agent_memory(fixture, index, "beta"; top_k=2, max_length=32)
            @test describe(single) == describe(batched[1])
            batched[1][1].metadata["source"] = "edited"
            @test batched[3][1].metadata["source"] == "beta"
            @test index.records[2].metadata["source"] == "beta"
        end
    end

    @testset "memory refresh preserves the old snapshot and exact Float32 columns" begin
        mktempdir() do directory
            path = joinpath(directory, "journal")
            store = load_agent_memory_store(path; create=true)
            append_agent_memory!(store, "alpha"; id="a", metadata=(; source="first"))
            # Normalizing (1,1) twice can move both Float32 components.
            original = ones(Float32, 2, 1)
            old = LifeAI.build_agent_memory_index(store, original)
            query = vec(original)
            prior = LifeAI.retrieve_agent_memory_context(old, "q", query; top_k=1)
            refresh = LifeAI.refresh_agent_memory_index
            @test refresh(old, store, zeros(2, 0)) === old
            @test_throws DimensionMismatch refresh(old, store, zeros(3, 0))
            @test_throws DimensionMismatch refresh(old, store, original)

            append_agent_memory!(store, "beta"; id="b", metadata=(; source="next"))
            append_agent_memory!(store, "gamma"; id="c", metadata=(; source="next"))
            loaded = load_agent_memory_store(path)
            appended = Float32[1 0; 1 1]
            updated = refresh(old, loaded, view(appended, :, :))
            rebuilt = LifeAI.build_agent_memory_index(store, hcat(original, appended))
            @test updated.store_sha256 == rebuilt.store_sha256 == agent_memory_fingerprint(loaded)
            @test updated.semantic.texts == ["alpha", "beta", "gamma"]
            @test updated.semantic.metadata == ["a", "b", "c"]
            @test updated.semantic.embeddings == rebuilt.semantic.embeddings
            @test updated.semantic.embeddings[:, 1:1] == old.semantic.embeddings
            @test old.semantic.texts == ["alpha"]
            @test old.store_sha256 == prior.store_sha256 != updated.store_sha256
            @test_throws ArgumentError LifeAI.validate_agent_memory_context(prior; store)
            current = LifeAI.retrieve_agent_memory_context(updated, "q", query; top_k=3)
            @test LifeAI.validate_agent_memory_context(current; store) === current
            @test [h.id for h in current.hits] == ["a", "b", "c"]
            @test current.hits[1].score == current.hits[2].score
            @test only(LifeAI.retrieve_agent_memory(
                updated, query; top_k=1, metadata_filter=(; source="next"),
            )).id == "b"
            appended .= 0
            loaded.records[2].metadata["source"] = "edited"
            old.records[1].metadata["source"] = "changed"
            @test updated.semantic.embeddings == rebuilt.semantic.embeddings
            @test updated.records[1].metadata["source"] == "first"
            @test updated.records[2].metadata["source"] == "next"
        end
    end

    @testset "memory refresh embeds only appended batches and rejects divergent journals" begin
        mktempdir() do directory
            path = joinpath(directory, "journal")
            store = load_agent_memory_store(path; create=true)
            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            append_agent_memory!(store, "alpha"; metadata=(; source="a"))
            prefix = load_agent_memory_store(path)
            old = LifeAI.build_agent_memory_index(fixture, store; dimension=2, max_length=32)
            empty!(fixture.batches)
            refresh = LifeAI.refresh_agent_memory_index
            options = (; max_length=32, batch_size=2)
            @test refresh(fixture, old, store; options...) === old
            @test_throws ArgumentError refresh(fixture, old, store; options..., batch_size=false)
            @test_throws ArgumentError refresh(fixture, old, store; max_length=0)
            for text in ("beta", "gamma", "delta")
                append_agent_memory!(store, text)
            end
            for shape in ((2, 0), (2, 2), (2, 4), (3, 3))
                @test_throws DimensionMismatch refresh(old, store, ones(shape))
            end
            for invalid in (0, Inf, NaN)
                @test_throws ArgumentError refresh(old, store, fill(invalid, 2, 3))
            end
            store.poisoned = true
            @test_throws ArgumentError refresh(fixture, old, store; options...)
            store.poisoned = false
            store.records[1].metadata["source"] = "b"
            @test_throws ArgumentError refresh(fixture, old, store; options...)
            # Even equal edited metadata cannot satisfy the original digest.
            old.records[1].metadata["source"] = "b"
            @test_throws ArgumentError refresh(fixture, old, store; options...)
            old.records[1].metadata["source"] = "a"
            store = load_agent_memory_store(path)
            @test isempty(fixture.batches)
            updated = refresh(fixture, old, store; options...)
            @test fixture.batches == [["beta", "gamma"], ["delta"]]
            @test updated.store_sha256 == agent_memory_fingerprint(store)
            empty!(fixture.batches)
            @test_throws ArgumentError refresh(fixture, updated, prefix; options...)
            @test isempty(fixture.batches)
            append_agent_memory!(store, "epsilon")
            latest = refresh(fixture, updated, store; options...)
            @test fixture.batches == [["epsilon"]]
            rebuilt = LifeAI.build_agent_memory_index(fixture, store; dimension=2, options...)
            @test latest.semantic.embeddings == rebuilt.semantic.embeddings
            @test latest.store_sha256 == rebuilt.store_sha256
        end
    end

    @testset "agent memory minimum score and optional context" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            for text in ("alpha", "beta")
                append_agent_memory!(store, text; id="id-$text", metadata=(; source=text))
            end
            index = LifeAI.build_agent_memory_index(store, Float32[1 0; 0 1])
            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            texts = ["alpha", "ambiguous", "beta", "alpha"]
            vectors = Float32[1 1 0 1; 0 1 1 0]
            for invalid in (true, -Inf, NaN, nextfloat(1.0), "1")
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "alpha"; top_k=2, min_score=invalid, max_length=32,
                )
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, texts; top_k=2, min_score=invalid, max_length=32,
                )
            end
            @test isempty(fixture.batches)
            options = (; top_k=2, min_score=1)
            hits = LifeAI.search_agent_memory(
                fixture, index, texts; options..., max_length=32, batch_size=2,
            )
            @test length.(fixture.batches) == [2, 2]
            ids(group) = [hit.id for hit in group]
            @test ids.(hits) == [["id-alpha"], [], ["id-beta"], ["id-alpha"]]
            @test ids.(LifeAI.retrieve_agent_memory(index, vectors; options...)) == ids.(hits)
            @test isempty(LifeAI.search_agent_memory(
                fixture, index, "ambiguous"; options..., max_length=32,
            ))
            @test isempty(LifeAI.retrieve_agent_memory(index, vectors[:, 2]; options...))
            hits[1][1].metadata["source"] = "edited"
            @test hits[4][1].metadata["source"] == "alpha"
            @test index.records[1].metadata["source"] == "alpha"

            @test LifeAI.retrieve_agent_memory_context(
                index, "ambiguous", vectors[:, 2]; options...,
            ) === nothing
            @test LifeAI.search_agent_memory_context(
                fixture, index, "ambiguous"; options..., max_length=32,
            ) === nothing
            @test_throws ArgumentError LifeAI.retrieve_agent_memory_context(
                index, "   ", vectors[:, 2]; options...,
            )
            context = LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; options..., max_length=32,
            )
            @test only(context.hits).id == "id-alpha"
            @test LifeAI.validate_agent_memory_context(context; store) === context
            @test LifeAI.retrieve_agent_memory_context(
                index, "alpha", vectors[:, 1]; options...,
            ).rendered == context.rendered
        end
    end

    @testset "Memory context snapshots and revalidation preserve every metadata limit" begin
        make_hit(rank, id, metadata) = LifeAI.AgentMemoryHit(rank, id, rank, "line\n记忆", 0.5f0, metadata)
        digest = _memory_test_hash("store")
        build(hits) = LifeAI.agent_memory_context("q", hits; store_sha256=digest)
        validate = LifeAI.validate_agent_memory_context
        fields = Dict("k$i" => "ok" for i in 1:MAX_AGENT_MEMORY_METADATA_ENTRIES)
        hit = make_hit(1, "a", fields)
        ctx = build([hit])
        empty!(fields)
        empty!(hit.metadata)
        metadata = only(ctx.hits).metadata
        @test length(metadata) == MAX_AGENT_MEMORY_METADATA_ENTRIES
        @test validate(ctx) === ctx
        metadata["extra"] = "invalid"
        @test_throws ArgumentError validate(ctx)
        empty!(metadata)
        metadata["a"^MAX_AGENT_MEMORY_METADATA_KEY_BYTES] = "x"^MAX_AGENT_MEMORY_METADATA_VALUE_BYTES
        @test validate(ctx) === ctx
        for (key, value) in (("", "x"), ("a"^(MAX_AGENT_MEMORY_METADATA_KEY_BYTES + 1), "x"),
                             ("k", "x"^(MAX_AGENT_MEMORY_METADATA_VALUE_BYTES + 1)))
            metadata[key] = value
            @test_throws ArgumentError validate(ctx)
            @test_throws ArgumentError build(ctx.hits)
            delete!(metadata, key)
        end
        empty!(metadata)
        for i in 1:4
            metadata[string(i)] = "a"^(MAX_AGENT_MEMORY_METADATA_VALUE_BYTES - 1)
        end
        @test validate(ctx) === ctx
        metadata["1"] *= "b"
        @test_throws ArgumentError validate(ctx)
        @test_throws ArgumentError make_hit(1, "a", Dict{Any,String}(:k => "x", "k" => "y"))

        # A new hit can replace a member of the public snapshot after construction.
        push!(ctx.hits, make_hit(2, "a", Dict()))
        empty!(metadata)
        @test_throws ArgumentError build(ctx.hits)
        @test_throws ArgumentError validate(ctx)
        ctx.hits[2] = make_hit(3, "b", Dict())
        @test_throws ArgumentError build(ctx.hits)
        @test_throws ArgumentError validate(ctx)
        ctx.hits[2] = make_hit(2, "b", Dict())
        @test_throws ArgumentError validate(ctx) # Stale rendered evidence.
        pop!(ctx.hits)
        @test validate(ctx) === ctx
    end

    @testset "Explicit memory IDs preserve request order and private snapshots" begin
        n = 97
        records = [AgentMemoryRecord("m$i", i, "entry $i", Dict("k" => string(i)),
                     _memory_test_hash("entry $i")) for i in 1:n]
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        index = LifeAI.build_agent_memory_index(store, ones(Float32, 2, n))
        for source in (store, index)
            select(ids) = LifeAI.select_agent_memory_context(source, "q", ids)
            for order in ([n], [n, 2, n-1, 1], collect(n:-1:1))
                context = select(Iterators.Stateful("m$i" for i in order))
                @test [h.id for h in context.hits] == ["m$i" for i in order]
                @test [h.sequence for h in context.hits] == order
                @test [h.rank for h in context.hits] == collect(eachindex(order))
                @test all(h -> h.score === 0.0f0, context.hits)
                @test LifeAI.validate_agent_memory_context(context; store) === context
                context.hits[1].metadata["k"] = "edited"
                @test source.records[n].metadata["k"] == string(n)
                @test_throws ArgumentError LifeAI.validate_agent_memory_context(context; store)
            end
            for ids in ((), ("m2", "m1", "m2"), ("m1", "missing"), ("missing", "m1"))
                @test_throws ArgumentError select(ids)
            end
        end
    end

    @testset "memory context budget counts escaped UTF-8 rows and preserves evidence" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            texts = ["长"^512, "甲🧠 \"quoted\" \\\n\t\0", "x"^1024, "乙", "z"]
            for (i, text) in enumerate(texts)
                append_agent_memory!(
                    store, text; id="note-$i", metadata=(; source=iseven(i) ? "even" : "odd"),
                )
            end
            index = LifeAI.build_agent_memory_index(store, Float32[1 4 3 3 0; 0 3 4 4 1])
            query = Float32[1, 0]
            retrieve(limit; options...) = LifeAI.retrieve_agent_memory_context(
                index, "alpha", query; top_k=4, max_context_bytes=limit, options...,
            )
            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            search(limit; options...) = LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; top_k=4, max_length=32, max_context_bytes=limit, options...,
            )
            all_hits = LifeAI.retrieve_agent_memory(index, query; top_k=4)
            @test [h.id for h in all_hits] == ["note-$i" for i in 1:4]
            expected = LifeAI.render_agent_memory_context(all_hits[[2, 4]])
            cap = ncodeunits(expected)
            small = ncodeunits(LifeAI.render_agent_memory_context(all_hits[4:4]))
            @test length(expected) < cap
            @test occursin("\\\"quoted\\\"", expected)
            @test occursin("\\n\\t\\u0000", expected)
            signature(h) = (h.sequence, h.id, h.text, h.score, h.metadata)
            for get_context in (retrieve, search)
                exact = get_context(big(cap))
                @test exact.rendered == expected
                @test exact.rendered_sha256 == _memory_test_hash(expected)
                @test exact.query == "alpha"
                @test exact.store_sha256 == index.store_sha256
                @test [h.rank for h in exact.hits] == [1, 2]
                @test signature.(exact.hits) == signature.(all_hits[[2, 4]])
                @test LifeAI.validate_agent_memory_context(exact; store) === exact
                @test only(get_context(cap - 1).hits).id == "note-2"
                @test only(get_context(small).hits).id == "note-4"
                @test get_context(small - 1) === nothing
                @test get_context(0) === nothing
                @test get_context(small; top_k=3) === nothing
                @test get_context(small; min_score=0.7) === nothing
                @test get_context(small; metadata_filter=(; source="odd")) !== nothing
                @test get_context(cap; metadata_filter=(; source="even")).rendered == expected
                @test get_context(nothing).rendered == get_context(typemax(Int)).rendered ==
                    LifeAI.render_agent_memory_context(all_hits)
                exact.hits[1].metadata["source"] = "edited"
                @test index.records[2].metadata["source"] == "even"
                @test_throws ArgumentError LifeAI.validate_agent_memory_context(exact; store)
                @test_throws ArgumentError get_context(0; top_k=6)
            end
            # Invalid limits must fail before even a custom embedder is called.
            empty!(fixture.batches)
            for invalid in (-1, true, false, 1.0, Inf, missing, "100", big(typemax(Int)) + 1)
                @test_throws ArgumentError search(invalid; metadata_filter=(; absent="x"))
                @test_throws ArgumentError retrieve(invalid; metadata_filter=(; absent="x"))
            end
            @test isempty(fixture.batches)
            @test_throws ArgumentError LifeAI.retrieve_agent_memory_context(
                index, " ", query; top_k=1, max_context_bytes=0,
            )
            @test_throws DimensionMismatch LifeAI.retrieve_agent_memory_context(
                index, "alpha", ones(3); top_k=1, max_context_bytes=0,
            )
            @test_throws ArgumentError LifeAI.retrieve_agent_memory_context(
                index, "alpha", zeros(2); top_k=1, max_context_bytes=0,
            )
        end
    end

    struct _MemoryContextTokenizer <: LifeAI.AbstractTokenizer
        inputs::Vector{String}
    end

    function LifeAI.encode(t::_MemoryContextTokenizer, text::AbstractString; add_special_tokens=true)
        @test add_special_tokens === false
        push!(t.inputs, text)
        return ones(Int, length(text))
    end

    @testset "memory token limits cover complete escaped contexts and cross-row BPE" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            texts = ["x"^512, "e\u0301 \"quoted\"\\\n\0🧠", "y"^512, "乙"]
            for (i, text) in enumerate(texts)
                append_agent_memory!(store, text; id="row-$i", metadata=(; group=string(i % 2)))
            end
            index = LifeAI.build_agent_memory_index(store, Float32[1 4 3 3; 0 3 4 4])
            query = Float32[1, 0]
            hits = LifeAI.retrieve_agent_memory(index, query; top_k=4)
            render(rows) = LifeAI.render_agent_memory_context(hits[rows])
            expected = render([2, 4])
            first_only = render([2])
            byte_cap = ncodeunits(expected)
            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            retrieve(; kwargs...) = LifeAI.retrieve_agent_memory_context(
                index, "alpha", query; top_k=4, kwargs...,
            )
            search(; kwargs...) = LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; top_k=4, max_length=32, kwargs...,
            )
            # The only BPE merge crosses the object/comma boundary. Counting
            # the two rows independently would reject the second fitting row.
            bpe = LifeAI.fit_byte_bpe(["},", "},"]; vocab_size=260)
            plain = LifeAI.ByteTokenizer()
            nfc = LifeAI.ByteTokenizer(; normalization=:nfc)
            chars = LifeAI.fit_tokenizer(expected; add_unk=true)
            count_tokens(t) = length(LifeAI.encode(t, expected; add_special_tokens=false))
            @test count_tokens(bpe) == byte_cap - 1
            @test length(LifeAI.encode(bpe, expected; add_special_tokens=true)) == byte_cap + 1
            @test count_tokens(nfc) == byte_cap - 1
            @test count_tokens(chars) == length(expected) < byte_cap
            for get_context in (retrieve, search)
                empty!(fixture.batches)
                for invalid in ((; tokenizer=bpe), (; max_context_tokens=0),
                                (; tokenizer="bpe", max_context_tokens=20),
                                (; tokenizer=bpe, max_context_tokens=1, max_context_bytes=-1))
                    @test_throws ArgumentError get_context(; invalid...)
                end
                for invalid in (-1, true, false, 1.0, Inf, missing, "100", big(typemax(Int)) + 1)
                    @test_throws ArgumentError get_context(; tokenizer=bpe, max_context_tokens=invalid)
                end
                @test isempty(fixture.batches)
                for tokenizer in (plain, nfc, chars, bpe)
                    cap = count_tokens(tokenizer)
                    options = (; tokenizer, max_context_tokens=big(cap))
                    context = get_context(; options...)
                    @test context.rendered == expected
                    @test [h.rank for h in context.hits] == [1, 2]
                    @test [h.sequence for h in context.hits] == [2, 4]
                    @test LifeAI.validate_agent_memory_context(context; store) === context
                    @test get_context(; options..., max_context_tokens=cap - 1).rendered == first_only
                    @test get_context(; options..., max_context_bytes=byte_cap).rendered == expected
                    @test get_context(; options..., max_context_bytes=byte_cap - 1).rendered == first_only
                    @test get_context(; options..., max_context_tokens=0) === nothing
                    @test get_context(; options..., max_context_bytes=0) === nothing
                    @test get_context(; options..., metadata_filter=(; group="1")) === nothing
                    @test get_context(; options..., min_score=0.7).rendered == first_only
                end
                recorder = _MemoryContextTokenizer(String[])
                @test get_context(; tokenizer=recorder, max_context_tokens=length(expected),
                                  max_context_bytes=byte_cap).rendered == expected
                @test recorder.inputs == [first_only, expected]
                empty!(recorder.inputs)
                @test get_context(; tokenizer=recorder, max_context_tokens=length(expected)).rendered == expected
                @test recorder.inputs == [render([1]), first_only, render([2, 3]), expected]
            end
            @test_throws ArgumentError retrieve(; tokenizer=LifeAI.fit_tokenizer("x"), max_context_tokens=50)
            @test_throws DimensionMismatch LifeAI.retrieve_agent_memory_context(
                index, "alpha", ones(3); top_k=1, tokenizer=bpe, max_context_tokens=0,
            )
        end
    end

    @testset "agent memory filters records before ranking" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            for (i, metadata) in enumerate((
                (; source="notes", room="west"),
                (; source="notes", room="east", tag=""),
                (; source="notes", room="east"),
                (; source="events", room="east"),
            ))
                append_agent_memory!(store, "item $i"; id="id-$i", metadata)
            end
            index = LifeAI.build_agent_memory_index(store, Float32[1 3 3 1; 0 4 4 0])
            query = Float32[1, 0]
            queries = Float32[1 -1 1; 0 0 0]
            fields = (; source="notes", room="east")
            options = (; metadata_filter=fields, top_k=3)
            full = LifeAI.retrieve_agent_memory(index, query; top_k=4)
            cutoff = full[3].score
            hits = LifeAI.retrieve_agent_memory(index, query; options..., min_score=cutoff)
            @test [h.id for h in hits] == ["id-2", "id-3"]
            @test [h.rank for h in hits] == [1, 2]
            @test [h.score for h in hits] == [h.score for h in full[3:4]]
            @test only(LifeAI.retrieve_agent_memory(
                index, query; top_k=1, metadata_filter=Dict("source"=>"notes", "room"=>"east"),
            )).id == "id-2"
            @test only(LifeAI.retrieve_agent_memory(
                index, query; top_k=4, metadata_filter=(; tag=""),
            )).id == "id-2"
            @test isempty(LifeAI.retrieve_agent_memory(
                index, query; options..., min_score=nextfloat(Float64(cutoff)),
            ))
            @test [h.id for h in LifeAI.retrieve_agent_memory(
                index, query; top_k=4, metadata_filter=Dict(),
            )] == [h.id for h in full]

            groups = LifeAI.retrieve_agent_memory(index, queries; options..., min_score=0)
            @test [length(group) for group in groups] == [2, 0, 2]
            groups[1][1].metadata["room"] = "changed"
            @test groups[3][1].metadata["room"] == index.records[2].metadata["room"] == "east"
            absent = (; top_k=1, metadata_filter=(; room="EAST"))
            @test all(isempty, LifeAI.retrieve_agent_memory(index, queries; absent...))
            @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, zeros(2); absent...)
            @test LifeAI.retrieve_agent_memory_context(index, "alpha", query; absent...) === nothing

            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            for invalid in ("notes", [1], (; room=1), Dict("" => "east"),
                            Dict{Any,String}("room"=>"east", :room=>"west"))
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "alpha"; top_k=1, metadata_filter=invalid, max_length=32,
                )
            end
            @test isempty(fixture.batches)
            searched = LifeAI.search_agent_memory(
                fixture, index, ["alpha", "beta"]; options..., max_length=32, batch_size=1,
            )
            @test [first(group).id for group in searched] == ["id-2", "id-2"]
            @test first(searched[1]).score == cutoff
            @test length.(fixture.batches) == [1, 1]
            @test LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; absent..., max_length=32,
            ) === nothing
            context = LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; options..., max_length=32,
            )
            @test LifeAI.validate_agent_memory_context(context; store) === context
            @test context.rendered == LifeAI.retrieve_agent_memory_context(
                index, "alpha", query; options...,
            ).rendered
            @test [h.id for h in context.hits] == ["id-2", "id-3"]
        end
    end

    @testset "Reusable memory filters snapshot membership on one index" begin
        n = 96
        record(i) = AgentMemoryRecord("m$i", i, "row", Dict(
            "source" => (isodd(i) ? "notes" : "report"),
            "group" => string(i % 5)), _memory_test_hash("row"))
        records = record.(1:n)
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        docs = repeat(Float32[1 -1 -4 3; 0 0 3 4], 1, n ÷ 4)
        index = LifeAI.build_agent_memory_index(store, docs)
        query = Float32[1, 0]
        queries = Float32[1 -1 0; 0 0 1]
        fixture = _MemoryEmbeddingFixture(Vector{String}[])
        fields = Dict("source" => "notes")
        exclusions = Set(["m1", "absent"])
        prepared = LifeAI.AgentMemoryFilter(index; metadata_filter=fields, exclude_ids=exclusions)
        empty!(fields)
        empty!(exclusions)
        fill!(prepared.mask, false)
        @test count(prepared.mask) == 47
        signature(hits) = [(h.rank, h.id, h.sequence, reinterpret(UInt32, h.score)) for h in hits]
        routine = (; metadata_filter=(; source="notes"), exclude_ids=["m1", "m5"])
        cached = (; metadata_filter=prepared, exclude_ids=("m5", "m5", "unknown"))
        expected = LifeAI.retrieve_agent_memory(index, queries; top_k=n, routine...)
        for options in ((; top_k=4, min_score=0),
                        (; top_k=9, group_by=:group, max_per_group=2),
                        (; top_k=9, group_by=:group, max_per_group=2,
                           mmr_lambda=0.25, mmr_candidates=64),
                        (; top_k=n))
            batches = LifeAI.retrieve_agent_memory(index, queries; cached..., options...)
            baseline = LifeAI.retrieve_agent_memory(index, queries; routine..., options...)
            @test signature.(batches) == signature.(baseline)
            @test signature.(LifeAI.retrieve_agent_memory(index, queries; cached..., top_k=n)) ==
                  signature.(expected)
        end
        @test length(LifeAI.retrieve_agent_memory(index, query; metadata_filter=prepared, top_k=n)) == 47
        @test length(first(expected)) == 46
        text = LifeAI.search_agent_memory(fixture, index, ["alpha", "beta"];
            batch_size=1, max_length=32, cached..., top_k=n)
        @test signature.(text) == signature.(expected[[1, 3]])
        context = LifeAI.retrieve_agent_memory_context(index, "alpha", query; cached..., top_k=3)
        from_text = LifeAI.search_agent_memory_context(fixture, index, "alpha"; cached...,
            top_k=3, max_length=32, max_context_bytes=sizeof(context.rendered))
        @test from_text.rendered == context.rendered
        @test LifeAI.validate_agent_memory_context(from_text; store) === from_text
        all_rows = LifeAI.AgentMemoryFilter(index)
        @test all(all_rows.mask)
        @test signature(LifeAI.retrieve_agent_memory(index, query; metadata_filter=all_rows)) ==
              signature(LifeAI.retrieve_agent_memory(index, query))
        no_rows = LifeAI.AgentMemoryFilter(index; metadata_filter=prepared,
            exclude_ids=collect(keys(store.by_id)))
        @test LifeAI.retrieve_agent_memory_context(index, "alpha", query; metadata_filter=no_rows) === nothing
        @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, query;
            metadata_filter=no_rows, exclude_ids=["bad id"])
        @test_throws ArgumentError LifeAI.AgentMemoryFilter(index; exclude_ids=[false])
        @test_throws ArgumentError LifeAI.AgentMemoryFilter(index; metadata_filter=(; source=1))

        # Membership is fixed, even if someone edits the index's metadata in place.
        index.records[3].metadata["source"] = "edited"
        @test signature(LifeAI.retrieve_agent_memory(index, query; top_k=n, cached...)) ==
              signature(first(expected))
        index.records[3].metadata["source"] = "notes"
        rebuilt = LifeAI.build_agent_memory_index(store, docs)
        push!(store.records, record(n + 1))
        store.by_id["m$(n+1)"] = n + 1
        refreshed = LifeAI.refresh_agent_memory_index(index, store, reshape(query, :, 1))
        empty!(fixture.batches)
        for stale in (rebuilt, refreshed)
            @test_throws ArgumentError LifeAI.retrieve_agent_memory(stale, query; cached...)
            @test_throws ArgumentError LifeAI.search_agent_memory(fixture, stale, "alpha";
                max_length=32, cached...)
        end
        @test isempty(fixture.batches)
        reverse!(index.records)
        @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, query; cached...)
        @test_throws ArgumentError LifeAI.AgentMemoryFilter(index)
        empty!(index.records)
        @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, query; cached...)
        @test_throws ArgumentError LifeAI.AgentMemoryFilter(index)
    end

    @testset "Exclude consumed IDs before group quotas, MMR and context budgets" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "journal"); create=true)
            sources = ("notes", "notes", "notes", "reports", "reports", "files", "events", "other")
            for (i, source) in enumerate(sources)
                metadata = (; source, visible=i == 8 ? "no" : "yes")
                append_agent_memory!(store, i == 3 ? "long "^80 : "row-$i"; id="m$i", metadata)
            end
            docs = Float32[1 1 4 4 3 0 -1 0; 0 0 3 -3 4 1 0 -1]
            index = LifeAI.build_agent_memory_index(store, docs)
            query = Float32[1, 0]
            retrieve(; kwargs...) = LifeAI.retrieve_agent_memory(index, query; top_k=3, kwargs...)
            ids(hits) = [h.id for h in hits]
            signature(hits) = [(h.rank, h.id, h.sequence, reinterpret(UInt32, h.score), h.metadata)
                               for h in hits]
            prior = retrieve(; top_k=2)
            @test ids(prior) == ["m1", "m2"]
            excluded = ids(prior)
            fresh = retrieve(; exclude_ids=excluded)
            @test ids(fresh) == ["m3", "m4", "m5"]
            @test [h.rank for h in fresh] == 1:3
            @test [h.score for h in fresh] == [h.score for h in retrieve(; top_k=8)[3:5]]
            for skipped in (Set(excluded), ("m2", "m1", "m2", "stale"),
                            [SubString("-m1", 2), SubString("-m2", 2)])
                @test signature(retrieve(; exclude_ids=skipped)) == signature(fresh)
            end
            for skipped in (nothing, (), String[], Set{String}(), ["M1", "not-in-index"])
                @test signature(retrieve(; exclude_ids=skipped)) == signature(retrieve())
            end
            notes = (; source="notes", visible="yes")
            @test ids(retrieve(; exclude_ids=excluded, metadata_filter=notes)) == ["m3"]
            @test ids(retrieve(; exclude_ids=excluded, min_score=first(fresh).score)) == ["m3", "m4"]
            @test ids(retrieve(; exclude_ids=excluded, metadata_filter=Dict())) == ids(fresh)
            all_ids = ids(retrieve(; top_k=8))
            @test isempty(retrieve(; exclude_ids=all_ids))
            @test LifeAI.retrieve_agent_memory_context(index, "alpha", query; exclude_ids=all_ids) === nothing
            @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, zeros(2); exclude_ids=all_ids)
            @test_throws ArgumentError retrieve(; top_k=9, exclude_ids=all_ids)

            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            for invalid in ("m1", :m1, true, missing, Dict("m1"=>1), reshape(["m1"], 1, 1),
                            ["m1", ""], ("m1", nothing), Any[1], [:m1], Set(["bad id"]), ["x"^129])
                @test_throws ArgumentError retrieve(; exclude_ids=invalid)
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "alpha"; max_length=32, exclude_ids=invalid,
                    metadata_filter=(; visible="absent"),
                )
            end
            @test isempty(fixture.batches)
            options = (; top_k=3, metadata_filter=(; visible="yes"), group_by=:source,
                       max_per_group=1, mmr_lambda=0, mmr_candidates=4, exclude_ids=excluded)
            result = LifeAI.retrieve_agent_memory(index, Float32[1 0 1; 0 1 0]; options...)
            searched = LifeAI.search_agent_memory(fixture, index, ["alpha", "beta", "alpha"];
                options..., max_length=32, batch_size=2)
            @test ids.(result) == [["m3", "m7", "m4"], ["m6", "m7", "m3"], ["m3", "m7", "m4"]]
            @test signature.(result) == signature.(searched)
            @test length.(fixture.batches) == [2, 1]
            @test LifeAI.search_agent_memory_context(
                fixture, index, "alpha"; max_length=32, exclude_ids=all_ids,
            ) === nothing

            expected = LifeAI.render_agent_memory_context(result[1][2:3])
            tokenizer = LifeAI.fit_byte_bpe(["},", "},"]; vocab_size=260)
            budget = (; options..., tokenizer, max_context_bytes=ncodeunits(expected),
                       max_context_tokens=length(LifeAI.encode(tokenizer, expected)))
            vector = LifeAI.retrieve_agent_memory_context(index, "alpha", query; budget...)
            text = LifeAI.search_agent_memory_context(fixture, index, "alpha"; max_length=32, budget...)
            @test text.rendered == vector.rendered == expected
            @test signature(vector.hits) == signature(text.hits)
            @test [h.rank for h in vector.hits] == 1:2
            @test LifeAI.validate_agent_memory_context(text; store) === text
            @test excluded == ["m1", "m2"]
            @test signature(retrieve(; top_k=2)) == signature(prior)
        end
    end

    @testset "Exclusion sets preserve ranking across sparse and small-pool boundaries" begin
        n = 128
        records = [AgentMemoryRecord("row-$i", i, "row", Dict("side" => string(i % 2)),
                     _memory_test_hash("row")) for i in 1:n]
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        docs = repeat(Float32[1 -1 -4 3; 0 0 3 4], 1, n ÷ 4)
        index = LifeAI.build_agent_memory_index(store, docs)
        queries = Float32[1 -1 0; 0 0 1]
        full = LifeAI.retrieve_agent_memory(index, queries; top_k=n)
        signature(hits) = [(h.id, reinterpret(UInt32, h.score)) for h in hits]
        for keep in (0, 4, 5, 16, 64, 127, 128)
            excluded = Set(r.id for r in records[(keep + 1):end])
            original = copy(excluded)
            for k in (1, 5, 16, 17)
                result = LifeAI.retrieve_agent_memory(index, queries; top_k=k,
                    exclude_ids=excluded, min_score=0)
                for (hits, all_hits) in zip(result, full)
                    expected = first(filter(h -> h.sequence <= keep && h.score >= 0, all_hits), k)
                    @test signature(hits) == signature(expected)
                end
            end
            @test excluded == original
        end

        # Only the request-local mask survives selection. Subsequent
        # changes to the caller's set cannot change that snapshot.
        ids = Set(["row-1", "row-6", "row-8"])
        @test LifeAI._agent_memory_exclusions(ids) === ids
        mask = LifeAI._agent_memory_eligible(index, nothing, ids)
        empty!(ids)
        @test findall(!, mask) == [1, 6, 8]
        @test_throws ArgumentError LifeAI._agent_memory_exclusions(Set(["row-1", "bad id"]))
        for len in (127, 128, 129, 100_000)
            repeated = fill("row-1", len)
            @test LifeAI._agent_memory_exclusions(repeated) == Set(["row-1"])
            repeated[end] = ""
            @test_throws ArgumentError LifeAI._agent_memory_exclusions(repeated)
        end
    end

    @testset "MMR diversifies filtered memory without changing cosine evidence" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "memory.jsonl"); create=true)
            for (i, text) in enumerate(("north "^80, "duplicate", "east", "west", "side", "opposite"))
                append_agent_memory!(store, text; id="m$i",
                                     metadata=(; source=i <= 4 ? "notes" : "other"))
            end
            embeddings = Float32[1 1 4 4 0 -1; 0 0 3 -3 1 0]
            index = LifeAI.build_agent_memory_index(store, embeddings)
            query = Float32[1, 0]
            retrieve(; kwargs...) = LifeAI.retrieve_agent_memory(index, query; top_k=3, kwargs...)
            ids(hits) = [hit.id for hit in hits]
            signature(hits) = [(h.rank, h.id, h.sequence, h.text, reinterpret(UInt32, h.score), h.metadata)
                               for h in hits]
            raw = retrieve(; top_k=6)
            @test ids(retrieve()) == ["m1", "m2", "m3"]
            @test signature(retrieve(; mmr_lambda=1)) == signature(retrieve())
            @test ids(retrieve(; mmr_lambda=0)) == ["m1", "m6", "m5"]
            @test ids(retrieve(; top_k=1, mmr_lambda=0)) == ["m1"]
            @test ids(retrieve(; mmr_lambda=0, mmr_candidates=big(3))) == ["m1", "m3", "m2"]
            @test ids(retrieve(; mmr_lambda=0.5, mmr_candidates=4)) == ["m1", "m2", "m3"]
            options = (; mmr_lambda=1//4, metadata_filter=(; source="notes"))
            diverse = retrieve(; options...)
            @test ids(diverse) == ["m1", "m3", "m4"]
            @test [h.rank for h in diverse] == [1, 2, 3]
            @test [h.score for h in diverse] == [h.score for h in raw[[1, 3, 4]]]
            cutoff = raw[3].score
            @test signature(retrieve(; mmr_lambda=0.25, min_score=cutoff)) == signature(diverse)
            @test ids(retrieve(; options..., min_score=nextfloat(Float64(cutoff)))) == ["m1", "m2"]
            @test isempty(retrieve(; mmr_lambda=0, metadata_filter=(; source="absent")))

            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            for invalid in ((; mmr_candidates=3), (; mmr_lambda=true), (; mmr_lambda=NaN),
                            (; mmr_lambda=Inf), (; mmr_lambda="0.5"), (; mmr_lambda=missing),
                            (; mmr_lambda=-eps()), (; mmr_lambda=nextfloat(1.0)),
                            ((; mmr_lambda=1, mmr_candidates=value)
                             for value in (2, 7, 3.0, true, big(typemax(Int)) + 1))...)
                @test_throws ArgumentError retrieve(; invalid...)
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "alpha"; top_k=3, max_length=32, invalid...,
                )
            end
            @test isempty(fixture.batches)
            vectors = Float32[1 0 1; 0 1 0]
            groups = LifeAI.retrieve_agent_memory(index, vectors; top_k=3, min_score=0.5, options...)
            searched = LifeAI.search_agent_memory(fixture, index, ["alpha", "beta", "alpha"];
                top_k=3, min_score=0.5, options..., max_length=32, batch_size=2)
            @test length.(fixture.batches) == [2, 1]
            @test signature.(groups) == signature.(searched)
            @test ids.(groups) == [ids(diverse), ["m3"], ids(diverse)]
            groups[1][1].metadata["source"] = "edited"
            @test groups[3][1].metadata["source"] == index.records[1].metadata["source"] == "notes"

            # Rerank first, then apply both budgets to those three results.
            # The longest hit is skipped and the other two retain their scores.
            expected = LifeAI.render_agent_memory_context(diverse[2:3])
            tokenizer = LifeAI.fit_byte_bpe(["},", "},"]; vocab_size=260)
            budget = (; top_k=3, options..., tokenizer, max_context_bytes=ncodeunits(expected),
                       max_context_tokens=length(LifeAI.encode(tokenizer, expected)))
            vector = LifeAI.retrieve_agent_memory_context(index, "alpha", query; budget...)
            text = LifeAI.search_agent_memory_context(fixture, index, "alpha"; max_length=32, budget...)
            @test text.rendered == vector.rendered == expected
            @test signature(vector.hits) == signature(text.hits)
            @test [h.rank for h in vector.hits] == [1, 2]
            @test [h.score for h in vector.hits] == [cutoff, cutoff]
            @test LifeAI.validate_agent_memory_context(vector; store) === vector
            @test LifeAI.validate_agent_memory_context(text; store) === text
        end
    end

    @testset "Per-query group limits fill the candidate pool before MMR" begin
        mktempdir() do directory
            store = load_agent_memory_store(joinpath(directory, "memory.jsonl"); create=true)
            for (i, source) in enumerate(("notes", "notes", "notes", nothing, nothing, "", "other"))
                metadata = isnothing(source) ? nothing : (; source)
                append_agent_memory!(store, i == 1 ? "long "^80 : "row-$i"; id="m$i", metadata)
            end
            embeddings = Float32[1 1 4 4 0 3 -1; 0 0 3 -3 1 4 0]
            index = LifeAI.build_agent_memory_index(store, embeddings)
            query = Float32[1, 0]
            options = (; top_k=4, group_by=:source, max_per_group=1)
            retrieve(; kwargs...) = LifeAI.retrieve_agent_memory(index, query; options..., kwargs...)
            ids(hits) = [h.id for h in hits]
            signature(hits) = [(h.rank, h.id, reinterpret(UInt32, h.score), h.metadata) for h in hits]
            raw = LifeAI.retrieve_agent_memory(index, query; top_k=7)
            @test ids(raw)[1:4] == ["m1", "m2", "m3", "m4"]
            grouped = retrieve(; group_by="source", max_per_group=big(1))
            @test ids(grouped) == ["m1", "m4", "m6", "m7"]
            @test [h.rank for h in grouped] == 1:4
            @test [h.score for h in grouped] == [h.score for h in raw[[1, 4, 5, 7]]]
            @test !haskey(grouped[2].metadata, "source")
            @test grouped[3].metadata["source"] == ""
            @test ids(retrieve(; max_per_group=2)) == ["m1", "m2", "m4", "m6"]
            @test ids(retrieve(; max_per_group=typemax(Int))) == ids(raw)[1:4]
            @test ids(retrieve(; group_by=:unknown)) == ["m1"]
            @test ids(retrieve(; top_k=7, metadata_filter=(; source="notes"))) == ["m1"]
            @test ids(retrieve(; metadata_filter=(; source=""))) == ["m6"]
            @test isempty(retrieve(; metadata_filter=(; source="missing")))
            @test ids(retrieve(; min_score=grouped[2].score)) == ["m1", "m4"]
            @test ids(retrieve(; min_score=nextfloat(Float64(grouped[2].score)))) == ["m1"]
            @test signature(retrieve(; mmr_lambda=1)) == signature(grouped)
            diverse = retrieve(; top_k=3, mmr_lambda=0, mmr_candidates=4)
            @test ids(diverse) == ["m1", "m7", "m6"]
            @test ids(retrieve(; top_k=3, mmr_lambda=0, mmr_candidates=3)) == ["m1", "m6", "m4"]

            fixture = _MemoryEmbeddingFixture(Vector{String}[])
            for invalid in ((; group_by=:source), (; max_per_group=1),
                            ((; group_by=value, max_per_group=1)
                             for value in (true, 7, "", "文"^43, missing))...,
                            ((; group_by=:source, max_per_group=value)
                             for value in (true, 0, -1, 1.0, "1", missing, big(typemax(Int))+1))...)
                @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, query; invalid...)
                @test_throws ArgumentError LifeAI.search_agent_memory(
                    fixture, index, "alpha"; max_length=32, invalid...,
                )
            end
            @test isempty(fixture.batches)
            groups = LifeAI.retrieve_agent_memory(index, Float32[1 0 1; 0 1 0]; options...)
            searched = LifeAI.search_agent_memory(fixture, index, ["alpha", "beta", "alpha"];
                options..., max_length=32, batch_size=2)
            @test length.(fixture.batches) == [2, 1]
            @test ids.(groups) == [ids(grouped), ["m5", "m6", "m3", "m7"], ids(grouped)]
            @test signature.(groups) == signature.(searched)
            groups[1][1].metadata["source"] = "edited"
            @test groups[3][1].metadata["source"] == index.records[1].metadata["source"] == "notes"

            # Group and rerank first. A skipped record cannot re-open its group.
            expected = LifeAI.render_agent_memory_context(diverse[2:3])
            tokenizer = LifeAI.fit_byte_bpe(["},", "},"]; vocab_size=260)
            budget = (; options..., top_k=3, mmr_lambda=0, mmr_candidates=4, tokenizer,
                       max_context_bytes=ncodeunits(expected),
                       max_context_tokens=length(LifeAI.encode(tokenizer, expected)))
            vector = LifeAI.retrieve_agent_memory_context(index, "alpha", query; budget...)
            text = LifeAI.search_agent_memory_context(fixture, index, "alpha"; max_length=32, budget...)
            @test text.rendered == vector.rendered == expected
            @test signature(vector.hits) == signature(text.hits)
            @test [h.rank for h in vector.hits] == [1, 2]
            @test LifeAI.validate_agent_memory_context(vector; store) === vector
            @test LifeAI.validate_agent_memory_context(text; store) === text
        end
    end

    @testset "Group quotas preserve journal ties across the candidate pool boundary" begin
        n = 192
        records = [
            AgentMemoryRecord("row-$i", i, "row", Dict("group" => string(i % 19),
                               "half" => string(i % 2)), _memory_test_hash("row")) for i in 1:n
        ]
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        # Later entries beat some members of both full and partially filled groups.
        # Interleaved, repeated scores force ties at local and global cutoffs.
        docs = repeat(Float32[-1 -4 -3 0 3 4 1 1; 0 3 4 1 4 3 0 0], 1, n ÷ 8)
        index = LifeAI.build_agent_memory_index(store, docs)
        queries = Float32[1 -1 0; 0 0 1]
        full = LifeAI.retrieve_agent_memory(index, queries; top_k=n)
        for k in (5, 16, 17, 32, 33), limit in (1, 2, 4), field in ("group", "half")
            result = LifeAI.retrieve_agent_memory(index, queries; top_k=k, group_by=field,
                max_per_group=limit, min_score=-0.5)
            for (all_hits, hits) in zip(full, result)
                expected = Int[]
                counts = Dict{String,Int}()
                for h in all_hits
                    h.score < -0.5 && break
                    key = h.metadata[field]
                    count = get(counts, key, 0)
                    count >= limit && continue
                    counts[key] = count + 1
                    push!(expected, h.sequence)
                    length(expected) == k && break
                end
                @test [h.sequence for h in hits] == expected
            end
        end

        # Cross both the sparse cutoff and the 32-candidate boundary.
        # Each column should select new winners without changing the filter.
        for keep in (n ÷ 16, n ÷ 16 + 1, n - 1)
            excluded = ["row-$i" for i in (keep + 1):n]
            prepared = LifeAI.AgentMemoryFilter(index; exclude_ids=excluded)
            for k in (32, 33, 64)
                result = LifeAI.retrieve_agent_memory(index, queries; top_k=k,
                    metadata_filter=prepared, group_by=:half, max_per_group=1)
                for (all_hits, hits) in zip(full, result)
                    matching = filter(h -> h.sequence <= keep, all_hits)
                    winners = unique(h -> h.metadata["half"], matching)
                    @test [(h.sequence, h.score) for h in hits] ==
                          [(h.sequence, h.score) for h in winners]
                end
                @test count(prepared.mask) == keep
            end
        end
        fixture = _MemoryEmbeddingFixture(Vector{String}[])
        opts = (; top_k=9, group_by=:group, max_per_group=1,
                  mmr_lambda=0.5, mmr_candidates=64)
        searched = LifeAI.search_agent_memory(fixture, index, ["alpha", "beta", "alpha"];
            max_length=32, batch_size=1, opts...)
        retrieved = LifeAI.retrieve_agent_memory(index, queries[:, [1, 3, 1]]; opts...)
        signature(hits) = [(h.id, reinterpret(UInt32, h.score)) for h in hits]
        @test signature.(searched) == signature.(retrieved)
        @test signature(searched[1]) == signature(searched[3])

        # Synthetic score rows exercise the sign of zero without a BLAS
        # multiplication first reducing it to positive zero.
        for k in (5, 33)
            groups = LifeAI._agent_memory_groups(index, nothing, k, :half, 1)
            scores = fill(-0.0f0, n)
            scores[[6, 7, 11]] .= 0.0f0
            workspace = LifeAI._qwen3_semantic_workspace(index.semantic, k, 0, groups)
            order = LifeAI._qwen3_semantic_order!(scores, workspace.k, workspace.workspace, 0, groups)
            @test order == [6, 7]
            fill!(scores, -0.0f0)
            @test LifeAI._qwen3_semantic_order!(scores, workspace.k, workspace.workspace, 0, groups) ==
                  [1, 2]
            for invalid in (NaN32, Inf32, -Inf32)
                fill!(scores, 0.0f0)
                scores[end] = invalid
                @test_throws ArgumentError LifeAI._qwen3_semantic_order!(
                    scores, workspace.k, workspace.workspace, 0, groups,
                )
            end
        end

        # With two winners per group the even source keeps one negative
        # zero, while the odd source gets two earlier positive zeros.
        groups = LifeAI._agent_memory_groups(index, nothing, 33, :half, 2)
        workspace = LifeAI._qwen3_semantic_workspace(index.semantic, 33, 0, groups)
        scores = fill(-0.0f0, n)
        scores[[6, 7, 11, 15]] .= 0.0f0
        @test LifeAI._qwen3_semantic_order!(scores, workspace.k, workspace.workspace, 0, groups) ==
              [6, 7, 11, 2]
        fill!(scores, 1.0f0)
        scores[end] = -Inf32
        @test_throws ArgumentError LifeAI._qwen3_semantic_order!(
            scores, workspace.k, workspace.workspace, 0, groups,
        )
    end

    @testset "Multi-record quotas keep journal order across interleaved groups" begin
        n = 256
        records = AgentMemoryRecord[]
        for i in 1:n
            # Groups of size 16, 48, 64 and 1 straddle several quotas.
            metadata = Dict{String,String}()
            if i % 16 != 0
                metadata["source"] = i % 4 == 0 ? "" : i % 4 == 1 ? "notes" : "unique-$i"
            end
            push!(records, AgentMemoryRecord("m$i", i, "row", metadata, _memory_test_hash("row")))
        end
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        docs = repeat(Float32[1 3 -3 -1 -4 4 0 0; 0 4 4 0 3 3 1 -1], 1, n ÷ 8)
        index = LifeAI.build_agent_memory_index(store, docs)
        queries = Float32[1 -1 0; 0 0 1]
        full = LifeAI.retrieve_agent_memory(index, queries; top_k=n)
        signature(hits) = [(h.id, reinterpret(UInt32, h.score)) for h in hits]
        for keep in (n ÷ 16, n ÷ 16 + 1, n)
            prepared = LifeAI.AgentMemoryFilter(index; exclude_ids=["m$i" for i in keep+1:n])
            for limit in (2, 3, 16, 17, 48, 64)
                result = LifeAI.retrieve_agent_memory(index, queries; top_k=96,
                    metadata_filter=prepared, group_by=:source, max_per_group=limit)
                for (ranked, hits) in zip(full, result)
                    counts = Dict{Union{String,Nothing},Int}()
                    expected = filter(ranked) do h
                        h.sequence <= keep || return false
                        group = get(h.metadata, "source", nothing)
                        counts[group] = get(counts, group, 0) + 1
                        return counts[group] <= limit
                    end
                    @test signature(hits) == signature(first(expected, 96))
                end
                @test count(prepared.mask) == keep
            end
        end
    end

    @testset "Group positions cover the compact index boundary" begin
        # Exercise the last row on both sides without building a large
        # embedding index. Only the grouping step reads record metadata.
        a = (; metadata=Dict("source" => "a"))
        b = (; metadata=Dict("source" => "b"))
        for n in (65_535, 65_536)
            records = [isodd(i) ? a : b for i in 1:n]
            groups = LifeAI._agent_memory_groups((; records), nothing, 33, :source, 2)
            scores = zeros(Float32, n)
            scores[end-3:end] .= Float32[2, 4, 3, 1]
            order = LifeAI._stable_topk_workspace(scores, 4)
            @test LifeAI._qwen3_semantic_order!(scores, 4, order, nothing, groups) ==
                  [n-2, n-1, n-3, n]
        end
    end

    @testset "filtered memory matches a full scan for large and small top_k" begin
        # Many tied scores straddle the cutoff in both ranking algorithms.
        n = 256
        records = [
            AgentMemoryRecord("row-$i", i, "row", Dict("group" => string(i % 3)),
                              _memory_test_hash("row"))
            for i in 1:n
        ]
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        embeddings = repeat(Float32[1 -1 3 -3; 0 0 4 4], 1, n ÷ 4)
        index = LifeAI.build_agent_memory_index(store, embeddings)
        queries = Float32[1 -1 0; 0 0 -1]
        full = LifeAI.retrieve_agent_memory(index, queries; top_k=n)
        for k in (1, 16, 17, 64, n)
            groups = LifeAI.retrieve_agent_memory(
                index, queries; top_k=k, metadata_filter=(; group="1"),
            )
            for (all_hits, hits) in zip(full, groups)
                expected = first(filter(h -> h.metadata["group"] == "1", all_hits), k)
                @test [(h.id, h.score) for h in hits] == [(h.id, h.score) for h in expected]
                @test [h.rank for h in hits] == collect(1:length(expected))
            end
        end
    end

    @testset "sparse filters preserve full-product scores and journal positions" begin
        # These shapes can use different BLAS reductions if scoring is narrowed
        # to the matching columns. Exercise both sides of the sparse cutoff.
        rng = Xoshiro(550)
        n, d = 1280, 129
        records = [
            AgentMemoryRecord("row-$i", i, "text $i",
                Dict("bucket" => string(i % 32), "kind" => (i == 1 || i % 32 == 0 ? "a" : "b")),
                _memory_test_hash("text $i"))
            for i in 1:n
        ]
        store = AgentMemoryStore("in-memory", records, Dict(r.id => r.sequence for r in records))
        documents = randn(rng, Float32, d, n)
        documents[:, 32:32:640] .= documents[:, 32] # ties across both ranking paths
        index = LifeAI.build_agent_memory_index(store, documents)
        queries = hcat(documents[:, 32], randn(rng, Float32, d, 2))
        full = LifeAI.retrieve_agent_memory(index, queries; top_k=n)
        signature(hits) = [(h.id, h.sequence, h.text, h.score, h.metadata) for h in hits]
        for fields in ((; bucket="0"), (; kind="a"), (; kind="a", bucket="0")), k in (5, 17, n)
            groups = LifeAI.retrieve_agent_memory(index, queries; top_k=k, metadata_filter=fields)
            for (all_hits, hits) in zip(full, groups)
                matches = filter(h -> all(h.metadata[String(key)] == value
                    for (key, value) in pairs(fields)), all_hits)
                @test isequal(signature(hits), signature(first(matches, k)))
                @test [h.rank for h in hits] == collect(1:length(hits))
            end
        end
        options = (; top_k=n, metadata_filter=(; bucket="0"))
        query = queries[:, 2]
        hits = LifeAI.retrieve_agent_memory(index, query; options...)
        cutoff = hits[17].score
        for min_score in (cutoff, nextfloat(Float64(cutoff)))
            actual = LifeAI.retrieve_agent_memory(index, query; options..., min_score)
            @test signature(actual) == signature(filter(h -> h.score >= min_score, hits))
        end
        @test_throws DimensionMismatch LifeAI.retrieve_agent_memory(index, ones(d - 1); options...)
        @test_throws ArgumentError LifeAI.retrieve_agent_memory(index, zeros(d); options...)

        fixture = _MemoryEmbeddingFixture(Vector{String}[])
        small = LifeAI.build_agent_memory_index(store, documents[1:2, :])
        groups = LifeAI.search_agent_memory(
            fixture, small, ["alpha", "beta", "alpha"]; options..., max_length=32, batch_size=2,
        )
        expected = LifeAI.retrieve_agent_memory(small, Float32[1 0 1; 0 1 0]; options...)
        @test signature.(groups) == signature.(expected)
        groups[1][1].metadata["bucket"] = "edited"
        @test groups[3][1].metadata["bucket"] == "0"
    end
end

@testset "memory resource and persistence contracts" begin
    mktempdir() do directory
        path = joinpath(directory, "memory.jsonl")
        store = load_agent_memory_store(path; create=true)
        @test_throws ArgumentError append_agent_memory!(
            store, "x"^(MAX_AGENT_MEMORY_TEXT_BYTES + 1),
        )
        @test_throws ArgumentError append_agent_memory!(
            store,
            "metadata entries";
            metadata=Dict("key-$index" => "value" for index in 1:(MAX_AGENT_MEMORY_METADATA_ENTRIES + 1)),
        )
        @test_throws ArgumentError append_agent_memory!(
            store,
            "metadata key";
            metadata=Dict("k"^(MAX_AGENT_MEMORY_METADATA_KEY_BYTES + 1) => "value"),
        )
        @test_throws ArgumentError append_agent_memory!(
            store,
            "metadata value";
            metadata=Dict("key" => "v"^(MAX_AGENT_MEMORY_METADATA_VALUE_BYTES + 1)),
        )
        @test !ispath(path)
        @test !store.poisoned
    end

    @test_throws ArgumentError _agent_memory_record(
        _memory_test_row(sequence=big(typemax(Int)) + 1), 1,
    )
    @test_throws ArgumentError _agent_memory_record(_memory_test_row(sequence=true), 1)
    @test_throws ArgumentError _agent_memory_record(_memory_test_row(sequence=0), 1)
    primitive_metadata = _memory_test_row()
    primitive_metadata["metadata"] = Any[1]
    @test_throws ArgumentError _agent_memory_record(primitive_metadata, 1)

    mktempdir() do directory
        record = AgentMemoryRecord(
            "duplicate-json", 1, "duplicate keys", Dict("source" => "test"),
            _memory_test_hash("duplicate keys"),
        )
        encoded = _agent_memory_record_json(record)
        top_duplicate = replace(
            encoded,
            "\"id\":\"duplicate-json\"" =>
                "\"id\":\"duplicate-json\",\"id\":\"duplicate-json\"",
        )
        nested_duplicate = replace(
            encoded,
            "\"key\":\"source\"" => "\"key\":\"source\",\"key\":\"source\"",
        )
        # Escape one character of each key. The same decoded fields must work
        # in ordinary rows and conflict with their unescaped spellings.
        escaped = replace(encoded, "\"id\"" => "\"\\u0069d\"", "\"key\"" => "\"k\\u0065y\"")
        path = joinpath(directory, "escaped.jsonl")
        write(path, escaped * "\n")
        chmod(path, 0o600)
        @test _agent_memory_record_json(only(load_agent_memory_store(path).records)) == encoded
        for (name, contents) in (
            ("duplicate-top.jsonl", top_duplicate),
            ("duplicate-nested.jsonl", nested_duplicate),
            ("escaped-top.jsonl", replace(top_duplicate, "\"id\"" => "\"\\u0069d\""; count=1)),
            ("escaped-nested.jsonl", replace(nested_duplicate, "\"key\"" => "\"k\\u0065y\""; count=1)),
            ("missing-field.jsonl", replace(encoded, "\"sequence\":1," => "")),
            ("unknown-field.jsonl", replace(encoded, "\"key\"" => "\"keys\"")),
        )
            path = joinpath(directory, name)
            write(path, contents * "\n")
            chmod(path, 0o600)
            @test_throws ArgumentError load_agent_memory_store(path)
        end

        secret = "must-not-appear-in-a-parser-diagnostic"
        malformed_cases = (
            replace(encoded, "\"key\"" => "\"$secret\""),
            replace(encoded, "\"id\"" => "\"\\uQQQQ$secret\""),
            "{\"$secret\":",
            "{\"$secret\":1,",
            "[\"$secret\",",
        )
        for (index, contents) in enumerate(malformed_cases)
            path = joinpath(directory, "malformed-$index.jsonl")
            write(path, contents * "\n")
            chmod(path, 0o600)
            error = try
                load_agent_memory_store(path)
                nothing
            catch caught
                caught
            end
            @test error isa ArgumentError
            @test !occursin(secret, sprint(showerror, error))
        end
    end

    mktempdir() do directory
        path = joinpath(directory, "oversized.jsonl")
        open(path, "w") do io
            truncate(io, MAX_AGENT_MEMORY_JOURNAL_BYTES + 1)
        end
        chmod(path, 0o600)
        @test_throws ArgumentError load_agent_memory_store(path)
    end

    mktempdir() do directory
        path = joinpath(directory, "oversized-line.jsonl")
        write(path, "x"^(MAX_AGENT_MEMORY_RECORD_BYTES + 1) * "\n")
        chmod(path, 0o600)
        @test_throws ArgumentError load_agent_memory_store(path)
    end

    mktempdir() do directory
        path = joinpath(directory, "missing-newline.jsonl")
        record = AgentMemoryRecord(
            "valid-record", 1, "valid JSON", Dict{String,String}(), _memory_test_hash("valid JSON"),
        )
        encoded = _agent_memory_record_json(record)
        write(path, encoded)
        chmod(path, 0o600)
        @test_throws ArgumentError load_agent_memory_store(path)
    end

    mktempdir() do directory
        path = joinpath(directory, "projected-limit.jsonl")
        open(path, "w") do io
            truncate(io, MAX_AGENT_MEMORY_JOURNAL_BYTES - 8)
        end
        chmod(path, 0o600)
        opened = stat(path)
        store = AgentMemoryStore(
            path,
            AgentMemoryRecord[],
            Dict{String,Int}(),
            opened.device,
            opened.inode,
            opened.size,
            false,
        )
        @test_throws ArgumentError append_agent_memory!(store, "would exceed limit"; id="limit")
        @test stat(path).size == MAX_AGENT_MEMORY_JOURNAL_BYTES - 8
        @test isempty(store.records)
        @test !store.poisoned
    end

    if Sys.isunix()
        mktempdir() do directory
            path = joinpath(directory, "permissions.jsonl")
            write(path, "")
            chmod(path, 0o644)
            @test_throws ArgumentError load_agent_memory_store(path)
            chmod(path, 0o600)
            @test isempty(load_agent_memory_store(path).records)
        end

        mktempdir() do directory
            path = joinpath(directory, "linked.jsonl")
            alias = joinpath(directory, "alias.jsonl")
            write(path, "")
            chmod(path, 0o600)
            Base.Filesystem.hardlink(path, alias)
            @test_throws ArgumentError load_agent_memory_store(path)
        end
    end
end
