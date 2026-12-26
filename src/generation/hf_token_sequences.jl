# One node per proper prefix. Its vocabulary IDs are sorted, and a zero
# target marks a complete label. A leaf needs no node or extra stop token.
struct _HFSequenceNode
    ids::Vector{Int}
    targets::Vector{Int}
end
_HFSequenceNode() = _HFSequenceNode(Int[], Int[])

struct _HFTokenTrie
    nodes::Vector{_HFSequenceNode}
    interior_ids::Set{Int}
    longest::Int
end

function _hf_token_trie(sequences, vocab_size)
    sequences === nothing && return nothing
    sequences isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "allowed_token_sequences must be a nonempty vector or tuple of token sequences"))
    _sampling_length(sequences, "allowed_token_sequences")
    paths = sizehint!(Vector{Int}[], length(sequences))
    total = 0
    for path in sequences
        path isa Union{Tuple,AbstractVector} || throw(ArgumentError(
            "each allowed_token_sequences entry must be a vector or tuple of token IDs"))
        total += _sampling_length(path, "allowed_token_sequences entry")
        total <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
            "allowed_token_sequences exceeds the total limit of $MAX_SAMPLING_VOCAB_SIZE IDs"))
        push!(paths, Int[_hf_control_token_id(id, vocab_size, "allowed_token_sequences ID")
                         for id in path])
    end
    return _hf_sorted_token_trie(sort!(paths))
end

function _hf_sorted_token_trie(paths)
    # Lexicographic order puts shorter prefixes first. While inserting a
    # path we only need to check the last edge at each node, even for ties.
    nodes = [_HFSequenceNode()]
    interior = Set{Int}()
    for path in paths
        node = first(nodes)
        for (depth, id) in enumerate(path)
            terminal = depth == length(path)
            if isempty(node.ids) || last(node.ids) != id
                push!(node.ids, id)
                if terminal
                    push!(node.targets, 0)
                else
                    push!(interior, id)
                    push!(nodes, _HFSequenceNode())
                    push!(node.targets, length(nodes))
                end
            end
            target = last(node.targets)
            terminal == iszero(target) || throw(ArgumentError(
                "an allowed token sequence cannot be a proper prefix of another"))
            terminal || (node = nodes[target])
        end
    end
    return _HFTokenTrie(nodes, interior, maximum(length, paths))
end

# Scoring permits a label and its extensions. Check this restriction only
# when generation first needs the trie, without reordering the saved paths.
mutable struct _HFCandidateTrieCache
    const guard::ReentrantLock
    trie::Union{Nothing,_HFTokenTrie}
end
_HFCandidateTrieCache() = _HFCandidateTrieCache(ReentrantLock(), nothing)

function _hf_candidate_trie!(cache::_HFCandidateTrieCache, paths, order)
    return lock(cache.guard) do
        if cache.trie === nothing
            cache.trie = _hf_sorted_token_trie(view(paths, order))
        end
        return cache.trie::_HFTokenTrie
    end
end

# Only the current node is request-local. No generated prefix is rescanned.
mutable struct _HFSequenceCursor
    const trie::_HFTokenTrie
    position::Int
end

function _hf_sequence_cursor(policy, budget, stops)
    trie = policy.allowed_token_sequences
    trie === nothing && return nothing
    budget == 0 || budget >= trie.longest || throw(ArgumentError(
        "max_new_tokens must fit the longest allowed token sequence ($(trie.longest))"))
    isdisjoint(stops, trie.interior_ids) || throw(ArgumentError(
        "a stop token may only end an allowed token sequence"))
    return _HFSequenceCursor(trie, 1)
end

_hf_step_policy(policy, ::Nothing) = policy
function _hf_step_policy(policy, cursor::_HFSequenceCursor)
    ids = cursor.trie.nodes[cursor.position].ids
    return _HFTokenPolicy(ids, policy.logit_bias, policy.scores, nothing)
end

_hf_advance_sequence!(::Nothing, token_id) = false
function _hf_advance_sequence!(cursor::_HFSequenceCursor, token_id)
    node = cursor.trie.nodes[cursor.position]
    i = searchsortedfirst(node.ids, token_id)
    i <= length(node.ids) && node.ids[i] == token_id ||
        throw(ArgumentError("selected token is outside the allowed sequences"))
    cursor.position = node.targets[i]
    return iszero(cursor.position)
end
