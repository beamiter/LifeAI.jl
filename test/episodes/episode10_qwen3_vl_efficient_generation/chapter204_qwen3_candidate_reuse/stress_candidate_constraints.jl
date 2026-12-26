# Standalone CPU stress test. Run with julia --project=. -t4 and this file's path.
module Chapter204CandidateConstraints
using Test
using Random: Xoshiro
import LifeAI

structure(trie) = (trie.longest, trie.interior_ids, [(n.ids, n.targets) for n in trie.nodes])

function check_paths(paths)
    saved = deepcopy(paths)
    plan = LifeAI.prepare_hf_candidates(paths; vocab_size=32)
    # Determine conflicts directly from the input, independently of sorting.
    conflict = any(length(p) < length(q) && p == q[1:length(p)] for p in paths, q in paths)
    if conflict
        @test_throws ArgumentError LifeAI._hf_token_trie(paths, 10)
        @test_throws ArgumentError LifeAI._hf_token_trie(plan, 10)
        @test_throws ArgumentError LifeAI._hf_token_trie(plan, 32)
    else
        policy = LifeAI._hf_token_policy(10; allowed_token_sequences=plan)
        trie = policy.allowed_token_sequences
        @test LifeAI._hf_token_trie(plan, 32) === trie
        @test structure(trie) == structure(LifeAI._hf_token_trie(paths, 10))
        for path in paths
            cursor = LifeAI._hf_sequence_cursor(policy, plan.longest, Int[])
            for (d, id) in enumerate(path)
                # Enumerate all matching paths instead of consulting the trie.
                expected = sort(unique(p[d] for p in saved if length(p) >= d &&
                    p[1:d-1] == path[1:d-1]))
                @test LifeAI._hf_step_policy(policy, cursor).allowed_token_ids == expected
                @test LifeAI._hf_advance_sequence!(cursor, id) == (d == length(path))
            end
        end
    end
    @test collect(plan) == paths == saved
    return conflict
end

@testset "Random constrained candidate prefixes" begin
    rng = Xoshiro(204)
    conflicts = 0
    for trial in 1:4096
        paths = [rand(rng, 1:10, rand(rng, 1:6)) for _ in 1:rand(rng, 1:16)]
        trial % 5 == 0 && push!(paths, copy(first(paths)))
        trial % 8 == 0 && push!(paths, [first(paths); 1])
        conflicts += check_paths(paths)
    end
    println((; valid=4096 - conflicts, conflicts))
end

@testset "256 concurrent constrained requests share one trie" begin
    rng = Xoshiro(205)
    paths = [rand(rng, 1:32, 5) for _ in 1:4096]
    plan = LifeAI.prepare_hf_candidates(paths; vocab_size=32)
    tasks = map(1:256) do i
        Threads.@spawn begin
            policy = LifeAI._hf_token_policy(32; allowed_token_sequences=plan)
            cursor = LifeAI._hf_sequence_cursor(policy, 5, Int[])
            for (d, id) in enumerate(paths[i])
                yield()
                @assert LifeAI._hf_advance_sequence!(cursor, id) == (d == 5)
            end
            cursor.trie
        end
    end
    tries = fetch.(tasks)
    @test all(t === first(tries) for t in tries)
    @test structure(first(tries)) == structure(LifeAI._hf_token_trie(paths, 32))
end
end
