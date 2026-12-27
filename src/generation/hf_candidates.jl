# A stable sort puts equal paths next to each other, earliest input first.
# Compact the order as well as the paths so the decision search can keep
# breaking score ties by input position without another sort.
function _hf_candidate_index(paths, order)
    keep = trues(length(paths))
    for j in 2:length(order)
        keep[order[j]] = paths[order[j]] != paths[order[j - 1]]
    end
    original = findall(keep)
    length(original) == length(paths) && return original, paths, order
    rank = cumsum(keep)
    distinct_order = [rank[i] for i in order if keep[i]]
    return original, paths[original], distinct_order
end

"""
    HFCandidateSet

A reusable snapshot of one-based token ID sequences. Build it with
[`prepare_hf_candidates`](@ref). `length(set)` includes duplicates,
`set.longest` gives the largest token count, and `set[i]` returns an
independent copy of the i-th sequence. Treat the internal arrays as
read-only. A set can be used concurrently with different prompts.
"""
struct HFCandidateSet
    longest::Int
    _max_id::Int
    _paths::Vector{Vector{Int}}
    _order::Vector{Int}
    _original::Vector{Int}
    _distinct::Vector{Vector{Int}}
    _distinct_order::Vector{Int}
    _cache::_HFCandidateTrieCache

    function HFCandidateSet(candidates; vocab_size, tokenizer=nothing)
        width = _strict_host_int(vocab_size, "vocab_size")
        width > 0 || throw(ArgumentError("vocab_size must be positive"))
        (; paths, longest) = _hf_prepare_continuations(candidates, width; tokenizer)
        order = sortperm(paths)
        original, distinct, distinct_order = _hf_candidate_index(paths, order)
        return new(longest, maximum(maximum, paths), paths, order,
                   original, distinct, distinct_order, _HFCandidateTrieCache())
    end
end

Base.length(set::HFCandidateSet) = length(set._paths)
Base.firstindex(::HFCandidateSet) = 1
Base.lastindex(set::HFCandidateSet) = length(set)
Base.getindex(set::HFCandidateSet, i::Integer) = copy(set._paths[i])
Base.eltype(::Type{HFCandidateSet}) = Vector{Int}
Base.iterate(set::HFCandidateSet, i=1) = i > length(set) ? nothing : (set[i], i + 1)

function Base.show(io::IO, set::HFCandidateSet)
    print(io, "HFCandidateSet(count=", length(set), ", distinct=",
        length(set._original), ", longest=", set.longest, ")")
end

"""
    prepare_hf_candidates(bundle, candidates)
    prepare_hf_candidates(tokenizer, candidates)
    prepare_hf_candidates(prompt::HFScoringPrompt, candidates)
    prepare_hf_candidates(candidates; vocab_size, tokenizer=nothing)

Encode a fixed list of answers once and cache its stable prefix order.
Supply nonempty strings or nonempty one-based token sequences as for
[`score_hf_continuations`](@ref). Strings require a tokenizer. A Qwen3 or
GPT-2 tokenizer can be supplied directly without loading a model. Preparing
against a scoring prompt also checks its candidate length limit.

Pass the result in place of the candidate list to full scoring, top-k
or decision calls. It stores token IDs, independent of the model and
tokenizer. Use it only with compatible token mappings. A new target may
have a different vocabulary width as long as all IDs fit. Rebuild the
set after changing how answers are tokenized.

For constrained generation, pass `allowed_token_sequences=set`. A trie is
built on first use and shared across requests. A candidate that is a proper
prefix of another is valid for scoring but prevents constrained generation.
"""
prepare_hf_candidates(candidates; vocab_size, tokenizer=nothing) =
    HFCandidateSet(candidates; vocab_size, tokenizer)

function prepare_hf_candidates(tokenizer::Union{HFQwen3Tokenizer,HFGPT2Tokenizer}, candidates)
    return prepare_hf_candidates(candidates; vocab_size=vocab_size(tokenizer), tokenizer)
end

function prepare_hf_candidates(bundle, candidates)
    return prepare_hf_candidates(candidates; vocab_size=bundle.model.vocab_size,
                                 tokenizer=bundle.tokenizer)
end

function prepare_hf_candidates(prompt::HFScoringPrompt, candidates)
    set = prepare_hf_candidates(candidates; prompt.vocab_size, prompt.tokenizer)
    _hf_check_candidate_limit(prompt, set.longest)
    return set
end

function _hf_check_candidate_vocab(set, vocab_size)
    set._max_id <= vocab_size || throw(ArgumentError(
        "candidate token ID $(set._max_id) exceeds target vocabulary size $vocab_size"))
end

function _hf_prepare_continuations(set::HFCandidateSet, vocab_size; tokenizer=nothing, ranking=:sum)
    _hf_check_ranking(ranking)
    _hf_check_candidate_vocab(set, vocab_size)
    return (; paths=set._paths, order=set._order, set.longest, ranking, vocab_size, set)
end

function _hf_token_trie(set::HFCandidateSet, vocab_size)
    _hf_check_candidate_vocab(set, vocab_size)
    return _hf_candidate_trie!(set._cache, set._distinct, set._distinct_order)
end

_hf_path_order(prepared) = haskey(prepared, :order) ? prepared.order : sortperm(prepared.paths)

# A one-shot call or the final report in a group can take ownership of raw
# input copies. Earlier reports and reusable sets need independent IDs.
_hf_output_path(prepared, ids) =
    haskey(prepared, :set) || get(prepared, :shared, false) ? copy(ids) : ids
