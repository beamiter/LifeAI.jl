using BFloat16s: BFloat16
using LinearAlgebra: mul!, norm

const QWEN3_EMBEDDING_RETRIEVAL_INSTRUCTION =
    "Given a web search query, retrieve relevant passages that answer the query"

"""
    qwen3_embedding_query(query; instruction=...)

Apply the instruction-aware query format frozen by the official
SentenceTransformers configuration. Documents are embedded without this
prefix.
"""
function qwen3_embedding_query(
    query::AbstractString;
    instruction::AbstractString=QWEN3_EMBEDDING_RETRIEVAL_INSTRUCTION,
)
    isempty(instruction) && throw(ArgumentError(
        "embedding query instruction must not be empty",
    ))
    isempty(query) && throw(ArgumentError("embedding query must not be empty"))
    return "Instruct: $(String(instruction))\nQuery:$(String(query))"
end

function _qwen3_embedding_text_list(texts)
    if texts isa AbstractString
        values = [String(texts)]
    elseif texts isa Vector{String}
        values = copy(texts)
    else
        raw_values = try
            collect(texts)
        catch error
            error isa InterruptException && rethrow()
            error isa MethodError || rethrow()
            throw(ArgumentError(
                "embedding input must be a string or iterable of strings",
            ))
        end
        all(value -> value isa AbstractString, raw_values) ||
            throw(ArgumentError(
                "embedding texts must contain only strings",
            ))
        values = vec(String.(raw_values))
    end
    isempty(values) && throw(ArgumentError(
        "embedding input must contain at least one text",
    ))
    any(isempty, values) && throw(ArgumentError(
        "embedding texts must not be empty",
    ))
    return values
end

"""
    prepare_qwen3_embedding_inputs(
        tokenizer,
        texts;
        max_length=8192,
        padding_side=:left,
    )

Tokenize, right-truncate the text payload while preserving the official final
`<|endoftext|>`, and pad a batch with the exact imported Qwen3-Embedding
tokenizer. Returned token ids are LifeAI 1-based and shaped `(sequence,
batch)`, matching the native model paths.
"""
function prepare_qwen3_embedding_inputs(
    tokenizer::HFQwen3Tokenizer,
    texts;
    max_length::Integer=8_192,
    padding_side::Symbol=:left,
)
    tokenizer.profile === :embedding || throw(ArgumentError(
        "prepare_qwen3_embedding_inputs requires an embedding-profile tokenizer",
    ))
    padding_side in (:left, :right) || throw(ArgumentError(
        "padding_side must be :left or :right",
    ))
    resolved_max_length = _strict_host_int(max_length, "max_length")
    1 <= resolved_max_length <= tokenizer.model_max_length || throw(ArgumentError(
        "max_length must be in 1:$(tokenizer.model_max_length)",
    ))
    text_values = _qwen3_embedding_text_list(texts)
    ids = Vector{Vector{Int}}(undef, length(text_values))
    original_lengths = Vector{Int}(undef, length(text_values))
    truncated = falses(length(text_values))
    for batch in eachindex(text_values)
        values = encode(tokenizer, text_values[batch]; add_special_tokens=true)
        isempty(values) && throw(ArgumentError(
            "every embedding text must encode to at least one token",
        ))
        original_lengths[batch] = length(values)
        if length(values) > resolved_max_length
            # Keep only the prefix and the mandatory final token. A view would
            # retain the full, potentially very long encoding until padding.
            prefix = values[1:resolved_max_length]
            prefix[end] = last(values)
            ids[batch] = prefix
            truncated[batch] = true
        else
            ids[batch] = values
        end
    end
    lengths = length.(ids)
    sequence_length = maximum(lengths)
    pad_id = special_token_id(tokenizer, :pad)
    pad_id === nothing && throw(ArgumentError(
        "embedding tokenizer does not define a padding token",
    ))
    tokens = fill(Int(pad_id), sequence_length, length(ids))
    attention_mask = falses(sequence_length, length(ids))
    for batch in eachindex(ids)
        length_i = lengths[batch]
        target = padding_side === :left ?
            ((sequence_length - length_i + 1):sequence_length) :
            (1:length_i)
        tokens[target, batch] = ids[batch]
        attention_mask[target, batch] .= true
    end
    return (;
        tokens,
        attention_mask,
        lengths,
        original_lengths,
        truncated,
        texts=Tuple(text_values),
        padding_side,
    )
end

function _qwen3_embedding_bool_mask(attention_mask, sequence_length, batch_size)
    size(attention_mask) == (sequence_length, batch_size) || throw(
        DimensionMismatch(
            "attention_mask must have shape ($sequence_length, $batch_size)",
        ),
    )
    all(
        value -> value isa Bool ||
            (value isa Integer && (value == 0 || value == 1)),
        attention_mask,
    ) || throw(ArgumentError(
        "attention_mask values must be Bool or integer zero/one",
    ))
    mask = Bool.(attention_mask)
    for batch in 1:batch_size
        column = view(mask, :, batch)
        start = findfirst(column)
        start === nothing && throw(ArgumentError(
            "every attention_mask column must contain at least one valid token",
        ))
        all(view(column, start:findlast(column))) || throw(ArgumentError(
            "valid tokens in each attention_mask column must be contiguous",
        ))
    end
    return mask
end

"""
    qwen3_last_token_pool(
        final_hidden,
        attention_mask;
        dimension=size(final_hidden, 1),
        minimum_dimension=1,
    )

Select the final valid token from `(hidden, sequence, batch)`, truncate the
leading MRL dimensions, then normalize each vector in Float32. Truncation
before normalization is part of the contract.
"""
function qwen3_last_token_pool(
    final_hidden::AbstractArray,
    attention_mask;
    dimension::Integer=size(final_hidden, 1),
    minimum_dimension::Integer=1,
)
    ndims(final_hidden) == 3 || throw(DimensionMismatch(
        "final_hidden must have shape (hidden, sequence, batch)",
    ))
    hidden_size, sequence_length, batch_size = size(final_hidden)
    resolved_minimum = _strict_host_int(minimum_dimension, "minimum_dimension")
    resolved_dimension = _strict_host_int(dimension, "dimension")
    1 <= resolved_minimum <= hidden_size || throw(ArgumentError(
        "minimum_dimension must be in 1:$hidden_size",
    ))
    resolved_minimum <= resolved_dimension <= hidden_size || throw(ArgumentError(
        "dimension must be in $resolved_minimum:$hidden_size",
    ))
    mask = _qwen3_embedding_bool_mask(
        attention_mask,
        sequence_length,
        batch_size,
    )
    return _qwen3_pool_validated(final_hidden, mask, resolved_dimension)
end

function _qwen3_pool_validated(final_hidden, mask, dimension)
    embeddings = Matrix{Float32}(undef, dimension, size(mask, 2))
    for batch in axes(embeddings, 2)
        last_token = findlast(view(mask, :, batch))
        pooled = view(embeddings, :, batch)
        # Keep device-to-host transfer limited to the selected MRL prefix.
        if final_hidden isa StridedArray
            pooled .= view(final_hidden, 1:dimension, last_token, batch)
        else
            pooled .= Array(final_hidden[1:dimension, last_token, batch])
        end
        all(isfinite, pooled) || throw(ArgumentError(
            "pooled embedding contains non-finite values",
        ))
        magnitude = norm(pooled)
        isfinite(magnitude) && magnitude > 0 || throw(ArgumentError(
            "pooled embedding must have a finite non-zero norm",
        ))
        pooled ./= magnitude
    end
    return embeddings
end

function _qwen3_embedding_forward_inputs(model, parameters, tokens, attention_mask, dimension)
    resolved_dimension = _strict_host_int(dimension, "dimension")
    _qwen3_validate_semantics(model)
    minimum_dimension = min(qwen3_embedding_spec().minimum_dimension, model.d_model)
    minimum_dimension <= resolved_dimension <= model.d_model || throw(ArgumentError(
        "dimension must be in $minimum_dimension:$(model.d_model)",
    ))
    eltype(parameters.token_embedding.weight) === BFloat16 || throw(ArgumentError(
        "hf_qwen3_embedding_forward requires a BFloat16 parameter tree",
    ))
    sequence_length, batch_size = size(tokens)
    sequence_length > 0 || throw(ArgumentError(
        "embedding tokens must contain at least one position",
    ))
    sequence_length <= model.max_seq_len || throw(ArgumentError(
        "embedding input exceeds model.max_seq_len",
    ))
    token_matrix = _strict_host_int_array(tokens, "embedding token ids")
    _validate_generation_ids(token_matrix, model.vocab_size)
    mask = _qwen3_embedding_bool_mask(
        attention_mask,
        sequence_length,
        batch_size,
    )
    return token_matrix, mask, resolved_dimension
end

"""
    hf_qwen3_embedding_forward(
        model,
        parameters,
        tokens,
        attention_mask;
        dimension=model.d_model,
    )

Run native BF16 Qwen3 hidden-state inference without allocating vocabulary
logits or retained KV caches, then apply mask-aware last-token/MRL pooling.
"""
function hf_qwen3_embedding_forward(
    model::GPTModel,
    parameters,
    tokens::AbstractMatrix,
    attention_mask;
    dimension::Integer=model.d_model,
)
    token_matrix, mask, resolved_dimension = _qwen3_embedding_forward_inputs(
        model, parameters, tokens, attention_mask, dimension,
    )
    sequence_length = size(token_matrix, 1)
    rope = first(values(model.blocks.layers)).attn.rope
    to_device = _bf16a_device_mover(parameters.token_embedding.weight)
    cos_table, sin_table = _bf16_rope_tables(rope; to_device)
    attention_bias = all(mask) ?
        _bf16a_causal_mask(sequence_length, sequence_length) :
        _bf16a_causal_padding_mask(mask)
    device_mask = to_device(attention_bias)
    caches = Vector{Any}(undef, model.num_layers)
    fill!(caches, nothing)
    result = _bf16a_forward_pass(
        model,
        parameters,
        token_matrix,
        caches,
        cos_table,
        sin_table,
        device_mask;
        start_pos=1,
        project_logits=false,
        capture_trace=false,
        capture_final_hidden=true,
    )
    embeddings = _qwen3_pool_validated(result.final_hidden, mask, resolved_dimension)
    return (;
        embeddings,
        attention_mask=mask,
    )
end

function _qwen3_text_inputs(bundle, texts, dimension, max_length, padding_side)
    hasproperty(bundle, :tokenizer) && hasproperty(bundle, :model) &&
        hasproperty(bundle, :parameters) || throw(ArgumentError(
            "embedding bundle must contain tokenizer, model, and parameters",
        ))
    resolved_max_length = _strict_host_int(max_length, "max_length")
    resolved_dimension = _strict_host_int(dimension, "dimension")
    resolved_max_length <= bundle.model.max_seq_len || throw(ArgumentError(
        "max_length exceeds the loaded embedding model context",
    ))
    inputs = prepare_qwen3_embedding_inputs(
        bundle.tokenizer,
        texts;
        max_length=resolved_max_length,
        padding_side,
    )
    return inputs, resolved_dimension
end

"""
    embed_texts(bundle, texts; dimension=bundle.model.d_model, max_length=...)

End-to-end Qwen3 embedding entry point for a bundle returned by
`load_hf_qwen3_embedding_bundle`.
"""
function embed_texts(
    bundle,
    texts;
    dimension::Integer=bundle.model.d_model,
    max_length::Integer=bundle.model.max_seq_len,
    padding_side::Symbol=:left,
)
    inputs, resolved_dimension = _qwen3_text_inputs(
        bundle, texts, dimension, max_length, padding_side,
    )
    forward = hf_qwen3_embedding_forward(
        bundle.model,
        bundle.parameters,
        inputs.tokens,
        inputs.attention_mask;
        dimension=resolved_dimension,
    )
    return merge(inputs, (; embeddings=forward.embeddings))
end

function _qwen3_normalized_columns(values::AbstractMatrix)
    matrix = values isa StridedMatrix ? Matrix{Float32}(values) : Float32.(Array(values))
    return _qwen3_normalize_columns!(matrix)
end

function _qwen3_normalize_columns!(matrix)
    all(isfinite, matrix) || throw(ArgumentError(
        "embedding matrix contains non-finite values",
    ))
    for column in eachcol(matrix)
        magnitude = norm(column)
        isfinite(magnitude) || throw(ArgumentError(
            "embedding matrix contains a column with non-finite norm",
        ))
        magnitude > 0 || throw(ArgumentError(
            "embedding matrix contains a zero-norm column",
        ))
        column ./= magnitude
    end
    return matrix
end

"""Return the cosine-similarity matrix for column-oriented embeddings."""
function qwen3_embedding_similarity(
    queries::AbstractMatrix,
    documents::AbstractMatrix,
)
    size(queries, 1) == size(documents, 1) || throw(DimensionMismatch(
        "query and document embeddings must have the same dimension",
    ))
    query_values = _qwen3_normalized_columns(queries)
    document_values = _qwen3_normalized_columns(documents)
    return transpose(query_values) * document_values
end

struct Qwen3SemanticMemory
    texts::Vector{String}
    embeddings::Matrix{Float32}
    metadata::Vector{Any}

    function Qwen3SemanticMemory(texts, embeddings, metadata)
        text_values = _qwen3_embedding_text_list(texts)
        embeddings isa AbstractMatrix || throw(ArgumentError(
            "semantic memory embeddings must be a matrix",
        ))
        raw_metadata = if metadata === nothing
            Any[nothing for _ in text_values]
        else
            applicable(iterate, metadata) || throw(ArgumentError(
                "semantic memory metadata must be iterable",
            ))
            Base.IteratorSize(typeof(metadata)) isa Base.HasShape{0} &&
                throw(ArgumentError(
                    "semantic memory metadata must be iterable",
                ))
            vec(collect(Any, metadata))
        end
        size(embeddings, 2) == length(text_values) || throw(DimensionMismatch(
            "embedding column count must match document count",
        ))
        length(raw_metadata) == length(text_values) || throw(DimensionMismatch(
            "metadata length must match document count",
        ))
        normalized = _qwen3_normalized_columns(embeddings)
        metadata_values = deepcopy(raw_metadata)
        return new(text_values, normalized, metadata_values)
    end

    # Both inputs already own normalized columns. Normalizing the prefix again
    # can change a Float32 score by one ulp and break ties after a refresh.
    global function _qwen3_concat_semantic_memory(
        prefix::Qwen3SemanticMemory, suffix::Qwen3SemanticMemory,
    )
        return new(
            vcat(getfield(prefix, :texts), getfield(suffix, :texts)),
            hcat(getfield(prefix, :embeddings), getfield(suffix, :embeddings)),
            deepcopy(vcat(getfield(prefix, :metadata), getfield(suffix, :metadata))),
        )
    end
end

Qwen3SemanticMemory(texts, embeddings) =
    Qwen3SemanticMemory(texts, embeddings, nothing)

# Public properties are defensive snapshots. Retrieval uses `getfield` below,
# so protecting ownership does not copy the embedding library on the hot path.
function Base.getproperty(memory::Qwen3SemanticMemory, name::Symbol)
    name === :texts && return copy(getfield(memory, :texts))
    name === :embeddings && return copy(getfield(memory, :embeddings))
    name === :metadata && return deepcopy(getfield(memory, :metadata))
    return getfield(memory, name)
end

function _qwen3_embedding_batch_size(texts, batch_size)
    limit = isnothing(batch_size) ? length(texts) : _strict_host_int(batch_size, "batch_size")
    limit > 0 || throw(ArgumentError("batch_size must be positive"))
    return min(limit, length(texts))
end

# Keep the original single forward by default. For bounded batches, allocate
# the final matrix only after the first forward has validated the dimension.
function _qwen3_embed_documents(bundle, texts; dimension, max_length, batch_size)
    limit = _qwen3_embedding_batch_size(texts, batch_size)
    embed(batch) = embed_texts(
        bundle, batch; dimension, max_length, padding_side=:left,
    ).embeddings
    limit >= length(texts) && return embed(texts)

    first_batch = embed(view(texts, 1:limit))
    output = similar(first_batch, size(first_batch, 1), length(texts))
    output[:, 1:limit] = first_batch
    for start in (limit + 1):limit:length(texts)
        columns = start:min(start + limit - 1, length(texts))
        output[:, columns] = embed(view(texts, columns))
    end
    return output
end

"""
    build_qwen3_semantic_memory(bundle, documents; metadata=nothing, batch_size=nothing, kwargs...)

Build an in-memory exact cosine index. Set a positive `batch_size` to limit
documents per embedding forward while preserving document and metadata order.
The default embeds all documents together. The final index stays in memory.
"""
function build_qwen3_semantic_memory(
    bundle,
    documents;
    metadata=nothing,
    dimension::Integer=bundle.model.d_model,
    max_length::Integer=bundle.model.max_seq_len,
    batch_size=nothing,
)
    texts = _qwen3_embedding_text_list(documents)
    embeddings = _qwen3_embed_documents(bundle, texts; dimension, max_length, batch_size)
    return Qwen3SemanticMemory(texts, embeddings, metadata)
end

function _qwen3_semantic_limits(memory, top_k, min_score)
    k = _strict_host_int(top_k, "top_k")
    n = length(getfield(memory, :texts))
    1 <= k <= n || throw(ArgumentError("top_k must be in 1:$n"))
    if min_score !== nothing
        min_score isa Real && !(min_score isa Bool) && isfinite(min_score) &&
            -1 <= min_score <= 1 || throw(ArgumentError(
                "min_score must be nothing or a finite real number in [-1, 1]",
            ))
    end
    return k
end

function _qwen3_semantic_order!(scores, k, workspace, min_score, eligible)
    all(isfinite, scores) || throw(ArgumentError(
        "semantic memory similarity scores must be finite",
    ))
    if eligible isa Vector{Int}
        # Positions are increasing so tied scores keep journal order.
        order = _stable_topk_order!(workspace, view(scores, eligible), k)
        for i in eachindex(order)
            order[i] = eligible[order[i]]
        end
    else
        if eligible !== nothing
            # k is capped at count(eligible), so no masked score can win.
            scores .= ifelse.(eligible, scores, -Inf32)
        end
        order = _stable_topk_order!(workspace, scores, k)
    end
    if min_score !== nothing
        # The qualifying hits form a prefix. Trim before copying metadata,
        # comparing against the caller's threshold without rounding it to Float32.
        rejected = findfirst(i -> scores[i] < min_score, order)
        rejected === nothing || (order = view(order, 1:(rejected - 1)))
    end
    return order
end

"""
    retrieve_qwen3_semantic_memory(memory, query_embedding; top_k=5, min_score=nothing)
    retrieve_qwen3_semantic_memory(memory, query_embeddings::AbstractMatrix; top_k=5, min_score=nothing)

Return ranked cosine hits for a vector, or one hit list per column for a
nonempty query matrix. Ties retain document order. Matrix retrieval reuses
one score row and at most `2 * top_k` document indices. Each query uses the
same Float32 product as single-query retrieval.

Set `min_score` to a finite real number in `[-1, 1]` to keep only hits with
`score >= min_score`. Each list can then have zero to `top_k` hits. The
default `nothing` returns all `top_k` hits without filtering.
"""
function retrieve_qwen3_semantic_memory(
    memory::Qwen3SemanticMemory,
    query_embedding::AbstractVector;
    top_k::Integer=5,
    min_score=nothing,
)
    return only(retrieve_qwen3_semantic_memory(
        memory, reshape(query_embedding, :, 1); top_k, min_score,
    ))
end

function retrieve_qwen3_semantic_memory(
    memory::Qwen3SemanticMemory,
    query_embeddings::AbstractMatrix;
    top_k::Integer=5,
    min_score=nothing,
)
    return _qwen3_retrieve_matrix(memory, query_embeddings; top_k, min_score)
end

function _qwen3_semantic_hits(memory::Qwen3SemanticMemory, order, scores)
    texts = getfield(memory, :texts)
    metadata = getfield(memory, :metadata)
    return [
        (;
            rank,
            index,
            text=texts[index],
            score=scores[index],
            metadata=deepcopy(metadata[index]),
        )
        for (rank, index) in enumerate(order)
    ]
end

# Keep one query column and one document score row across all model batches.
# The query buffer is private so callers and custom embedders retain their inputs.
@inline function _qwen3_semantic_workspace(memory, top_k, min_score, eligible=nothing)
    embeddings = getfield(memory, :embeddings)
    limit = _qwen3_semantic_limits(memory, top_k, min_score)
    k = if eligible === nothing
        limit
    else
        length(eligible) == size(embeddings, 2) || throw(DimensionMismatch(
            "memory record count does not match the embedding index",
        ))
        matches = count(eligible)
        # Narrower BLAS products may round differently. Keep the full product
        # and restrict ranking instead, sharing sparse positions across queries.
        if matches == length(eligible)
            eligible = nothing
        elseif 0 < matches <= length(eligible) ÷ 32
            # Even 64-bit positions add at most 1/16 of the Float32 score bytes.
            eligible = findall(eligible)
        end
        min(limit, matches)
    end
    return _qwen3_semantic_buffers(embeddings, k, min_score, eligible)
end

# Specialize the workspace tuple on the selected representation.
function _qwen3_semantic_buffers(embeddings, k, min_score, eligible)
    query = Matrix{Float32}(undef, size(embeddings, 1), 1)
    scores = Matrix{Float32}(undef, 1, iszero(k) ? 0 : size(embeddings, 2))
    row = vec(scores)
    workspace = _stable_topk_workspace(row, k)
    return (; embeddings, k, min_score, eligible, query, scores, row, workspace)
end

function _qwen3_retrieve_matrix(memory, query_embeddings; top_k, min_score, eligible=nothing, index=memory)
    size(query_embeddings, 1) == size(getfield(memory, :embeddings), 1) || throw(DimensionMismatch(
        "query embedding dimension does not match semantic memory",
    ))
    size(query_embeddings, 2) > 0 || throw(ArgumentError(
        "query embeddings must contain at least one column",
    ))
    search = _qwen3_semantic_workspace(memory, top_k, min_score, eligible)
    return _qwen3_retrieve_batch(index, search, query_embeddings)
end

function _qwen3_retrieve_batch(index, search, query_embeddings::AbstractMatrix)
    (; embeddings, k, min_score, eligible, query, scores, row, workspace) = search
    # Keep device transfers batched. Each host column uses the same Float32
    # normalization and matrix product as a single-query search.
    values = query_embeddings isa StridedMatrix ? query_embeddings : Array(query_embeddings)
    return map(axes(values, 2)) do column
        copyto!(query, view(values, :, column:column))
        _qwen3_normalize_columns!(query)
        iszero(k) && return _qwen3_semantic_hits(index, 1:0, row)
        mul!(scores, transpose(query), embeddings)
        order = _qwen3_semantic_order!(row, k, workspace, min_score, eligible)
        _qwen3_semantic_hits(index, order, row)
    end
end

"""
    search_qwen3_semantic_memory(bundle, memory, query; instruction, top_k=5, min_score=nothing, max_length)
    search_qwen3_semantic_memory(bundle, memory, queries::AbstractVector; batch_size=nothing, ...)

Embed a string and return its hits, or search a list of strings and return
one hit list per query in input order. With `batch_size`, each batch is
embedded and ranked before the next forward. Query vectors are not concatenated.
The inclusive `min_score` filter follows [`retrieve_qwen3_semantic_memory`](@ref)
and can produce an empty list for any query.
"""
function search_qwen3_semantic_memory(
    bundle,
    memory::Qwen3SemanticMemory,
    query::AbstractString;
    instruction::AbstractString=QWEN3_EMBEDDING_RETRIEVAL_INSTRUCTION,
    top_k::Integer=5,
    min_score=nothing,
    max_length::Integer=bundle.model.max_seq_len,
)
    return only(search_qwen3_semantic_memory(
        bundle, memory, [query]; instruction, top_k, min_score, max_length,
    ))
end

function search_qwen3_semantic_memory(
    bundle,
    memory::Qwen3SemanticMemory,
    queries::AbstractVector{<:AbstractString};
    instruction::AbstractString=QWEN3_EMBEDDING_RETRIEVAL_INSTRUCTION,
    top_k::Integer=5,
    min_score=nothing,
    max_length::Integer=bundle.model.max_seq_len,
    batch_size=nothing,
)
    search = _qwen3_semantic_workspace(memory, top_k, min_score)
    return _qwen3_search_batches(bundle, memory, search, queries; instruction, max_length, batch_size)
end

function _qwen3_search_batches(bundle, index, search, queries; instruction, max_length, batch_size)
    isempty(queries) && throw(ArgumentError("queries must not be empty"))
    formatted = [qwen3_embedding_query(query; instruction) for query in queries]
    limit = _qwen3_embedding_batch_size(formatted, batch_size)
    dimension = size(search.embeddings, 1)
    function lookup(batch)
        # Only the built-in embed_texts can split validation from the forward.
        # A custom method may also accept a named tuple carrying a GPTModel.
        if iszero(search.k) && bundle isa NamedTuple &&
            hasproperty(bundle, :model) && bundle.model isa GPTModel &&
            which(embed_texts, (typeof(bundle), typeof(batch))) === which(embed_texts, (Any, Any))
            inputs, dim = _qwen3_text_inputs(bundle, batch, dimension, max_length, :left)
            _qwen3_embedding_forward_inputs(
                bundle.model, bundle.parameters, inputs.tokens, inputs.attention_mask, dim,
            )
            return [_qwen3_semantic_hits(index, 1:0, search.row) for _ in batch]
        end
        values = embed_texts(bundle, batch; dimension, max_length, padding_side=:left).embeddings
        size(values) == (dimension, length(batch)) || throw(DimensionMismatch(
            "query embeddings must have shape ($dimension, $(length(batch)))",
        ))
        return _qwen3_retrieve_batch(index, search, values)
    end

    limit == length(formatted) && return lookup(formatted)
    # Metadata may have different types across batches. Let collect widen
    # the result as needed instead of fixing its element type on batch one.
    groups = (lookup(batch) for batch in Iterators.partition(formatted, limit))
    return collect(Iterators.flatten(groups))
end
