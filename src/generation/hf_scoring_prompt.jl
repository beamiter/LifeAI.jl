"""
    HFScoringPrompt

A reusable, prefilled prompt for [`score_hf_continuations`](@ref). Construct
one with [`prepare_hf_scoring`](@ref) or a vision or BF16 scoring helper.
The prompt owns its cache and first-token distribution. It retains references
to model weights and, when available, the tokenizer. Treat those and the
prompt internals as read-only. Prepare again after updating the model.

Calls on one prompt are serialized. Use separate prompts for parallel work.
"""
struct HFScoringPrompt{D,T,C,S}
    advance::D
    prompt_ids::Vector{Int}
    tokenizer::T
    vocab_size::Int
    max_candidate_tokens::Int
    context::C
    root::S
    guard::ReentrantLock
end

function Base.show(io::IO, prompt::HFScoringPrompt)
    print(io, "HFScoringPrompt(prompt_tokens=", length(prompt.prompt_ids),
        ", max_candidate_tokens=", prompt.max_candidate_tokens, ")")
end

function _hf_scoring_prompt(advance, prompt_ids, tokenizer, vocab_size, limit, logits, root)
    # The decoder can reuse its output buffer on the very next call. Retain a
    # private host column and compute its normalizer only once for all requests.
    column = _hf_scoring_column(logits, cpu_device(), vocab_size)
    context = _hf_logprob_context(column; snapshot=true)
    return HFScoringPrompt(advance, Vector{Int}(prompt_ids), tokenizer, vocab_size, limit,
                           context, root, ReentrantLock())
end

"""
    prepare_hf_scoring(bundle, prompt; max_candidate_tokens, cache=:dynamic)

Prefill a Qwen3 or GPT-2 text prompt once for repeated scoring. The prompt
may be text or one-based token IDs. Reserve enough context for the longest
future candidate. Its final token is predicted without appending it.
The maximum is per candidate and must be a positive integer.

Both `:dynamic` and `:static` retain the complete prompt. The static text
cache reserves the prompt length plus `max_candidate_tokens - 1` positions.
Each scoring call may change the candidates and ranking. You can use
`max_candidate_tokens=set.longest` with [`prepare_hf_candidates`](@ref).
A single-token list needs no decoder step.
"""
function prepare_hf_scoring(bundle, prompt; max_candidate_tokens, cache=:dynamic,
                            device=get_device(bundle.parameters))
    _hf_scoring_cache(cache)
    limit = _hf_scoring_limit(max_candidate_tokens)
    prompt_ids = _hf_scoring_prompt_ids(bundle, prompt)
    _hf_generation_limits(bundle.model, length(prompt_ids), limit)
    advance, logits, root = _hf_text_scoring_root(bundle, prompt_ids, limit, cache, device)
    return _hf_scoring_prompt(advance, prompt_ids, bundle.tokenizer, bundle.model.vocab_size,
                              limit, logits, root)
end

"""
    score_hf_continuations(prompt::HFScoringPrompt, candidates; ranking=:sum)
    score_hf_continuations(prompts, candidates; ranking=:sum)

Score a new candidate set from the prepared prompt without repeating prefill.
The result has the same fields as one-shot scoring. Candidate prefixes are
shared within a call. No candidate extends the prompt for future calls.
Use `:sum` for total log probability or `:mean` for average per token.

Pass a nonempty vector or tuple of prepared prompts for a vector of
independent reports in input order. Each distinct tokenizer must encode
the candidates identically. A [`HFCandidateSet`](@ref) supplies fixed IDs
directly. All prompts must accept the candidate IDs and lengths before
any decoder runs. Each prompt is scored separately, including repeats.
"""
function score_hf_continuations(prompt::HFScoringPrompt, candidates; ranking=:sum)
    prepared = _hf_prompt_continuations(prompt, candidates, ranking)
    return _hf_score_prepared(prompt, prepared)
end

function _hf_score_prepared(prompt, prepared)
    return lock(prompt.guard) do
        _hf_score_from_context(prompt.advance, copy(prompt.prompt_ids), prepared,
                               prompt.context, prompt.root)
    end
end

function score_hf_continuations(prompts::Union{AbstractVector,Tuple}, candidates; ranking=:sum)
    group, prepared = _hf_prompt_group(prompts, candidates, ranking)
    return _hf_map_prompts(_hf_score_prepared, group, prepared)
end

function _hf_prompt_continuations(prompt, candidates, ranking)
    prepared = _hf_prepare_continuations(candidates, prompt.vocab_size;
        tokenizer=prompt.tokenizer, ranking)
    _hf_check_candidate_limit(prompt, prepared.longest)
    return prepared
end

function _hf_check_candidate_limit(prompt, longest)
    longest <= prompt.max_candidate_tokens || throw(ArgumentError(
        "candidate exceeds max_candidate_tokens for the prepared prompt"))
end

function _hf_prompt_group(prompts, candidates, ranking)
    !isempty(prompts) && all(p -> p isa HFScoringPrompt, prompts) ||
        throw(ArgumentError("expected a nonempty collection of prepared scoring prompts"))
    group = collect(prompts)
    # Check the shared IDs against the narrowest vocabulary. Padding widths
    # can differ even when several prompts share the exact same tokenizer.
    width = minimum(p -> p.vocab_size, group)
    tokenizer = first(group).tokenizer
    prepared = _hf_prepare_continuations(candidates, width; tokenizer, ranking)
    for prompt in group
        _hf_check_candidate_limit(prompt, prepared.longest)
    end
    if !(candidates isa HFCandidateSet) && any(x -> x isa AbstractString, candidates)
        # IdSet hashes immutable tokenizers by value, including megabytes
        # of raw tokenizer JSON. A group typically uses just one tokenizer.
        others = Any[]
        for prompt in group
            current = prompt.tokenizer
            current === tokenizer && continue
            any(t -> t === current, others) && continue
            other = _hf_prompt_continuations(prompt, candidates, ranking)
            other.paths == prepared.paths || throw(ArgumentError(
                "candidate token IDs and order must match across prompts"))
            push!(others, current)
        end
    end
    return group, prepared
end

function _hf_map_prompts(f, group, prepared)
    # Sort after any distinct filtering. Single-token answers skip traversal.
    order = prepared.longest == 1 ? nothing : _hf_path_order(prepared)
    return map(eachindex(group)) do i
        prompt = group[i]
        inputs = merge(prepared, (; order, prompt.vocab_size, shared=i != lastindex(group)))
        f(prompt, inputs)
    end
end
