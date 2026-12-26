# Synthetic CPU benchmark, no model or tokenizer files required.
# julia --project=. benchmarks/hf_candidate_reuse.jl
import LifeAI
using Random: Xoshiro, shuffle!
using Statistics: median

# Keep each result observable, including the fresh scratch vector in an
# otherwise cached policy. The store happens outside the timed interval.
const _HF_CANDIDATE_RESULT = Ref{Any}()

function _candidate_trial(f)
    trial = @timed f()
    _HF_CANDIDATE_RESULT[] = trial.value
    return (trial.time, trial.bytes)
end

function _candidate_summary(samples)
    return (; median_us=round(1e6 * median(first.(samples)); digits=2),
            bytes=Int(median(last.(samples))))
end

function _candidate_compare(raw, reused, trials, equivalent=isequal)
    # Verify the complete reports, including decode counts, before timing.
    @assert equivalent(raw(), reused())
    _candidate_trial(raw)
    _candidate_trial(reused)
    pairs = map(1:trials) do i
        if isodd(i)
            (_candidate_trial(raw), _candidate_trial(reused))
        else
            second = _candidate_trial(reused)
            (_candidate_trial(raw), second)
        end
    end
    return (; raw=_candidate_summary(first.(pairs)), reused=_candidate_summary(last.(pairs)))
end

# The two policies have independent scratch buffers and can store different
# trie objects. Check the transitions rather than object identity.
function _candidate_policy_equal(a, b)
    x, y = a.allowed_token_sequences, b.allowed_token_sequences
    return x.longest == y.longest && x.interior_ids == y.interior_ids &&
        length(x.nodes) == length(y.nodes) &&
        all(u.ids == v.ids && u.targets == v.targets for (u, v) in zip(x.nodes, y.nodes))
end

# Time the lazy trie construction on a fresh set, excluding preparation.
function _candidate_first_policy(prepare, policy)
    plan = prepare()
    return _candidate_trial(() -> policy(plan))
end

function benchmark_hf_candidate_reuse()
    n, k, trials = 2048, 8, 31
    println((; julia=VERSION, cpu=Sys.CPU_NAME, candidates=n, k, trials))
    for (label, depth, copies) in ((:single, 1, 1), (:shared, 24, 1), (:duplicates, 24, 4))
        prefix = fill(n, depth - 1)
        paths = [[prefix; cld(i, copies)] for i in 1:n]
        shuffle!(Xoshiro(204), paths)
        logits = reshape(collect(range(-1f0, 1f0; length=n)), :, 1, 1)
        # Reuse one logits buffer so the benchmark excludes model inference.
        advance(_, parent) = (logits, parent + 1)
        prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, n, depth, logits, 1)
        prepare() = LifeAI.prepare_hf_candidates(prompt, paths)
        policy(p) = LifeAI._hf_token_policy(n; allowed_token_sequences=p)
        plan = prepare()
        @assert length(plan) == n && plan.longest == depth && plan[1] == paths[1]
        _candidate_trial(prepare)
        _candidate_first_policy(prepare, policy)
        GC.gc()
        preparation = _candidate_summary([_candidate_trial(prepare) for _ in 1:trials])
        first_policy = _candidate_summary([_candidate_first_policy(prepare, policy) for _ in 1:trials])
        score(p) = LifeAI.score_hf_continuations(prompt, p)
        top(p) = LifeAI.top_hf_continuations(prompt, p; k)
        decide(p) = LifeAI.decide_hf_continuation(prompt, p)
        println((; label, depth, copies, preparation, first_policy))
        for (operation, f) in ((:score, score), (:top, top), (:decide, decide), (:policy, policy))
            check = operation === :policy ? _candidate_policy_equal : isequal
            times = _candidate_compare(() -> f(paths), () -> f(plan), trials, check)
            println((; label, operation, times...))
        end
    end
    _HF_CANDIDATE_RESULT[] = nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    benchmark_hf_candidate_reuse()
end
