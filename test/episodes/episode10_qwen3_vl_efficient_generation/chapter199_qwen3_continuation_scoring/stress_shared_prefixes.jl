# Standalone CPU stress test. Run from the repository root with
# julia --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring/stress_shared_prefixes.jl
module Chapter199SharedPrefixes

using Test
using Random: Xoshiro, randn, shuffle!
using BFloat16s: BFloat16
import LifeAI
import LifeAI: _hf_prepare_continuations, _hf_score_continuations

function random_paths(rng, vocab)
    paths = Vector{Int}[]
    for _ in 1:rand(rng, 1:60)
        parent = isempty(paths) ? Int[] : rand(rng, paths)
        prefix = parent[1:rand(rng, 0:length(parent))]
        path = vcat(prefix, rand(rng, 1:vocab, rand(rng, 1:12)))
        push!(paths, path)
        rand(rng) < 0.35 && push!(paths, copy(path))
        rand(rng) < 0.65 && push!(paths, path[1:rand(rng, 1:length(path))])
    end
    return shuffle!(rng, paths)
end

# Build a small conditional model in input order. Every distinct prefix
# gets a column of raw logits, with column 1 representing the empty prefix.
function reference(rng, paths, vocab, T, uniform)
    edges = Dict{Tuple{Int,Int},Int}()
    visits = map(paths) do path
        nodes = Int[1]
        for i in 1:(length(path) - 1)
            child = get!(edges, (last(nodes), path[i]), length(edges) + 2)
            push!(nodes, child)
        end
        nodes
    end
    n = length(edges) + 1
    raw = uniform ? zeros(vocab, n) : randn(rng, vocab, n)
    table, reference_logits = if T === BFloat16
        # LLVM 18 on x86 can abort on vectorized BF16 conversions. Use the
        # same truncated bits for the model and its independent Float32 view.
        bits = UInt16.(reinterpret(UInt32, Float32.(raw)) .>> 16)
        reinterpret(BFloat16, bits), reinterpret(Float32, UInt32.(bits) .<< 16)
    else
        values = T.(raw)
        values, values
    end
    # Independently teacher-force each candidate over the entire vocabulary.
    expected = map(paths, visits) do path, nodes
        map(path, nodes) do id, node
            logits = Float64.(view(reference_logits, :, node))
            logits[id] - log(sum(exp, logits))
        end
    end
    return edges, table, expected
end

function matches(row, ids, expected)
    total = sum(expected)
    return row.token_ids == ids && length(row.token_logprobs) == length(ids) &&
        all(i -> abs(row.token_logprobs[i] - expected[i]) < 1e-12, eachindex(ids)) &&
        isapprox(row.logprob, total; atol=1e-11, rtol=1e-13) &&
        isapprox(row.mean_logprob, total / length(ids); atol=1e-12)
end

function check_tree(rng, paths, vocab, T; uniform=false)
    edges, table, expected = reference(rng, paths, vocab, T, uniform)
    for ranking in (:sum, :mean), shared in (false, true)
        prepared = _hf_prepare_continuations(paths, vocab; ranking)
        # Dynamic state is an immutable node ID. Shared storage holds the
        # node at each depth and only the position is saved for siblings.
        slots = zeros(Int, prepared.longest)
        slots[1] = 1
        seen = falses(size(table, 2))
        seen[1] = true
        # Reuse the logits buffer across branches. The first column must
        # never affect the scores returned for the last prompt position.
        buffer = fill(T(NaN), vocab, 2, 1)
        buffer[:, 2, 1] .= view(table, :, 1)
        function advance(id, parent)
            node = shared ? slots[parent] : parent
            child = edges[(node, id)]
            seen[child] && error("decoded prefix twice at node $child")
            seen[child] = true
            buffer[:, 2, 1] .= view(table, :, child)
            if shared
                slots[parent + 1] = child
                return buffer, parent + 1
            end
            return buffer, child
        end

        out = _hf_score_continuations(advance, [1], prepared, buffer, 1)
        @test out.decode_steps == length(edges) && all(seen)
        @test length(out.results) == length(paths)
        mismatch = findfirst(eachindex(paths)) do i
            !matches(out.results[i], paths[i], expected[i])
        end
        @test mismatch === nothing
        scores = [sum(x) / (ranking === :sum ? 1 : length(x)) for x in expected]
        @test scores[out.best_index] ≈ maximum(scores) atol=1e-11
        @test findfirst(==(paths[out.best_index]), paths) == out.best_index
    end
end

@testset "Chapter 199 — random shared prefixes" begin
    rng = Xoshiro(20261226)
    for T in (Float32, Float64, BFloat16), trial in 1:180
        @testset "$T tree $trial" begin
            vocab = rand(rng, 1:14)
            paths = random_paths(rng, vocab)
            check_tree(rng, paths, vocab, T; uniform=trial % 10 == 0)
        end
    end
end

@testset "Chapter 199 — deep, wide and repeatedly branching continuations" begin
    rng = Xoshiro(199)
    deep = [fill(1, 100_000), fill(1, 99_999), fill(1, 100_000), [fill(1, 30_000); 2; 3]]
    check_tree(rng, deep, 3, Float32)
    check_tree(rng, [[id, 1] for id in 1:1000], 1000, Float32)
    check_tree(rng, [[fill(1, n); 2; 2] for n in 0:900], 3, Float32)
end

end
