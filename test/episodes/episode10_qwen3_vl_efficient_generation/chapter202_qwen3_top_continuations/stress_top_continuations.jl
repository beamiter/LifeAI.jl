# Standalone CPU stress test, no model weights required.
# julia --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations/stress_top_continuations.jl
module Chapter202TopContinuations

using Test
using Random: Xoshiro, randn, shuffle!
using BFloat16s: BFloat16
import LifeAI

# Assign a unique state to each proper prefix in input order. The decoder
# reuses a single output buffer, and optionally overwrites its cache by depth.
function synthetic_prompt(make_logits, paths, shared)
    edges = Dict{Tuple{Int,Int},Int}()
    for path in paths
        node = 1
        for i in 1:(length(path) - 1)
            node = get!(edges, (node, path[i]), length(edges) + 2)
        end
    end
    table = make_logits(length(edges) + 1)
    vocab = size(table, 1)
    limit = maximum(length, paths)
    slots = zeros(Int, limit)
    slots[1] = 1
    calls = Ref(0)
    buffer = fill(eltype(table)(NaN), vocab, 2, 1)
    # Only the second column is meaningful. Copy storage directly for BF16.
    load!(node) = copyto!(buffer, vocab + 1, table, (node - 1) * vocab + 1, vocab)
    function advance(id, parent)
        calls[] += 1
        child = edges[(shared ? slots[parent] : parent, id)]
        load!(child)
        if shared
            slots[parent + 1] = child
            return buffer, parent + 1
        end
        return buffer, child
    end
    load!(1)
    prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, vocab, limit, buffer, 1)
    fill!(buffer, eltype(table)(NaN))
    return prompt, calls, length(edges)
end

function check_tree(make_logits, paths; shared=false, ks=(1, 2, length(paths)))
    prompt, calls, prefix_count = synthetic_prompt(make_logits, paths, shared)
    stats = Dict{Symbol,NamedTuple}()
    for ranking in (:sum, :mean)
        calls[] = 0
        full = LifeAI.score_hf_continuations(prompt, paths; ranking)
        @test full.decode_steps == calls[] == prefix_count
        # Stable sort preserves input order for duplicate and tied scores.
        field = ranking === :sum ? :logprob : :mean_logprob
        scores = [getproperty(row, field) for row in full.results]
        @test !any(isnan, scores)
        order = sortperm(scores; rev=true)
        @test first(order) == full.best_index
        for k in unique(ks)
            calls[] = 0
            top = LifeAI.top_hf_continuations(prompt, paths; k, ranking)
            chosen = order[1:k]
            @test top.indices == chosen
            @test isequal(top.results, full.results[chosen])
            @test top.prompt_ids == [1] && top.ranking === ranking
            @test top.decode_steps == calls[] <= prefix_count
            if k == 1
                stats[ranking] = (; winner=only(top.indices), visited=calls[], prefix_count)
            end
        end
    end
    return stats
end

function random_paths(rng, vocab)
    paths = Vector{Int}[]
    for _ in 1:rand(rng, 2:36)
        prior = isempty(paths) ? Int[] : rand(rng, paths)
        prefix = prior[1:rand(rng, 0:length(prior))]
        path = [prefix; rand(rng, 1:vocab, rand(rng, 1:10))]
        push!(paths, path)
        rand(rng) < 0.4 && push!(paths, copy(path))
        rand(rng) < 0.5 && push!(paths, path[1:rand(rng, 1:length(path))])
    end
    return shuffle!(rng, paths)
end

function random_logits(rng, T, vocab, n, trial)
    raw = if trial % 10 == 0
        zeros(Float32, vocab, n)
    elseif trial % 3 == 0
        rand(rng, Float32[-1000, -3, -0.0, +0.0, 1, 1000], vocab, n)
    else
        randn(rng, vocab, n)
    end
    if T === BFloat16
        # Avoid LLVM 18's vectorized BF16 conversion on x86.
        bits = UInt16.(reinterpret(UInt32, Float32.(raw)) .>> 16)
        return collect(reinterpret(BFloat16, bits))
    end
    return T.(raw)
end

@testset "Exact top continuations against exhaustive stable ordering" begin
    rng = Xoshiro(202)
    for T in (Float16, Float32, Float64, BFloat16), trial in 1:64
        @testset "$T tree $trial" begin
            vocab = rand(rng, 1:13)
            paths = random_paths(rng, vocab)
            ks = (1, rand(rng, eachindex(paths)), length(paths))
            check_tree(paths; shared=iseven(trial), ks) do n
                random_logits(rng, T, vocab, n, trial)
            end
        end
    end
end

@testset "Ties, extreme probabilities and recoverable mean scores" begin
    tied = [[4], [2], [2], [1], [4], [3]]
    check_tree(n -> zeros(4, n), tied; ks=eachindex(tied))
    paths = [[2, 1], [1], [2], [1, 2], [3, 4], [2], [3], [4]]
    for column in ([1.0, nextfloat(1.0), -50.0, -2000.0],
                   [floatmax(Float64), -floatmax(Float64), 0.0, floatmax(Float64)])
        check_tree(n -> repeat(column, 1, n), paths; ks=eachindex(paths))
    end
    # Every branch starts at -Inf, even the ones that finish before the
    # first input. A filled heap still has to retain ties in input order.
    low = [floatmax(Float64), -floatmax(Float64), -floatmax(Float64)]
    lost = [[2, 1], [3, 2, 3], [2], [3], [2]]
    stats = check_tree(n -> repeat(low, 1, n), lost; ks=eachindex(lost))
    @test stats[:sum].winner == stats[:mean].winner == 1
    singles = [[mod1(i, 3)] for i in 3:85]
    check_tree(n -> repeat(low, 1, n), singles; ks=(1, 16, 17, 51, length(singles)))

    # Finite equal losses can overflow in the sum while their exact mean
    # remains a finite tie between labels of different lengths.
    extreme = [[3, 3, 3], [2, 2], [2], [3, 2], [2, 2, 2]]
    stats = check_tree(n -> repeat([0.0, -1e308, -1e308], 1, n), extreme)
    @test stats[:sum].winner == 3
    @test stats[:mean].winner == 1

    # A weaker first token wins on mean score after near-certain suffixes.
    stats = check_tree([[1], [2, 1, 1, 1], [2], [2, 1, 1, 1]]; shared=true) do n
        table = repeat([0.0, -2000.0], 1, n)
        table[:, 1] = log.([0.7, 0.3])
        table
    end
    @test stats[:sum].winner == 1
    @test stats[:mean].winner == 2

    # Adding a zero-cost suffix can change the floating-point reduction
    # order. An incremental prefix sum must never discard the exact winner.
    for m in (31, 127, 1023, 1024, 1025, 4093)
        labels = [fill(1, m + d) for d in (1, 0, 2, 0)]
        check_tree(labels; shared=true) do n
            table = zeros(2, n)
            table[2, (m + 1):end] .= -2000.0
            table
        end
    end
end

@testset "Deep and wide searches with shared cached prefixes" begin
    deep = [fill(1, 100_000), [1], fill(1, 99_999), fill(1, 100_000)]
    stats = check_tree(n -> zeros(3, n), deep; shared=true)
    @test stats[:sum].winner == 2
    @test stats[:mean].winner == 1

    @test stats[:mean].visited == 99_999

    # At each depth one sibling terminates soon and the other keeps branching.
    nested = [[fill(1, d); 2; 1] for d in 0:700]
    check_tree(n -> zeros(Float32, 2, n), nested; shared=true)

    paths = vcat([[1]], [[id, 1, 2] for id in 2:1024])
    stats = check_tree(paths; shared=true) do n
        table = zeros(Float32, 1024, n)
        table[1, 1] = 100
        table
    end
    for ranking in (:sum, :mean)
        @test stats[ranking].winner == 1
        @test stats[ranking].prefix_count == 2046
        @test 10 * stats[ranking].visited < stats[ranking].prefix_count
    end
    @info "Wide tree, k=1" stats
end

end
