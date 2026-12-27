using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, default_rng

# Keep the three-argument call for arbitrary models. The built-in GPT output
# layers act independently on each position, including tied token embeddings.
_generation_forward(model, tokens, ps, st) = model(tokens, ps, st)
function _generation_forward(model::GPTModel, tokens, ps, st::NamedTuple)
    # The field-wise constructor can also wrap custom layers with state or
    # dependencies across positions. Preserve their original call shape.
    norm, head = model.final_norm, model.lm_head
    standard_norm = norm isa RMSNormLayer ||
        (norm isa LayerNorm && norm.dims === 1 && norm.shape == (model.d_model, 1) &&
         norm.activation === identity)
    standard_head = head isa TiedOutputProjection || (head isa Dense && head.activation === identity)
    standard_norm && standard_head || return model(tokens, ps, st)
    return _gpt_forward(model, tokens, ps, st, 1)
end

function _generation_stop_id(value, vocab_size)
    id = _strict_host_int(value, "stop token id")
    1 <= id <= vocab_size || throw(ArgumentError("stop token id is outside 1:$vocab_size"))
    return id
end

# Transfer device vectors once, but leave ranges lazy for validation.
_generation_host_stops(ids) =
    ids isa AbstractVector && !(ids isa Union{StridedVector,AbstractRange}) ? collect(ids) : ids

function _generation_check_callback(on_token)
    on_token === nothing || applicable(on_token, 1) || throw(ArgumentError(
        "`on_token` must accept one integer argument",
    ))
    return nothing
end

# Snapshot caller-owned stops before the first forward. A callback may
# modify the original collections while generation is in progress.
function _generation_stops(stop_token_ids, vocab_size, on_token)
    _generation_check_callback(on_token)
    stop_token_ids === nothing && return ()
    stop_token_ids isa Integer && return (_generation_stop_id(stop_token_ids, vocab_size),)
    stop_token_ids isa Union{AbstractVector,Tuple,AbstractSet} || throw(ArgumentError(
        "`stop_token_ids` must be an integer, vector, tuple, set or nothing",
    ))
    stops = Set{Int}()
    for id in _generation_host_stops(stop_token_ids)
        push!(stops, _generation_stop_id(id, vocab_size))
    end
    return stops
end

function _generation_minimum(value, budget, stops, vocab_size)
    n = _strict_host_int(value, "min_new_tokens")
    0 <= n <= budget || throw(ArgumentError("`min_new_tokens` must be in 0:max_new_tokens"))
    (iszero(n) || isempty(stops)) && return 0
    length(stops) < vocab_size || throw(ArgumentError(
        "`stop_token_ids` would suppress the entire vocabulary during `min_new_tokens`",
    ))
    return n
end

# A request owns one score buffer and one history when penalties are
# enabled. The penalty window is independent of the model context window.
function _generation_token(logits, rng, sampling, suppressed, history, vocab_size)
    if history === nothing && isempty(suppressed)
        return _sample_token(logits, rng, sampling)
    end
    length(logits) == vocab_size || throw(DimensionMismatch(
        "expected one logit per vocabulary entry for token controls",
    ))
    # Enforce the host sampling limit before copying an unfamiliar model's logits.
    history === nothing || _sampling_length(logits, "logits")
    scores = history === nothing ? logits : _hf_repetition_scores(logits, history, suppressed)
    id = _sample_token(scores, rng, sampling, nothing, suppressed)
    history === nothing || _hf_remember!(history, id)
    return id
end

# One KMP cursor per delimiter. A mismatch can leave a shorter prefix
# active even when the original tokens have slid out of the model window.
mutable struct _GenerationStopSequence
    const ids::Vector{Int}
    const fallback::Vector{Int}
    matched::Int
end

@inline function _generation_prefix(ids, fallback, k, token)
    while k > 0 && ids[k + 1] != token
        k = fallback[k]
    end
    return k + (ids[k + 1] == token)
end

function _generation_stop_sequences(sequences, vocab_size)
    sequences === nothing && return ()
    sequences isa Union{AbstractVector,Tuple} || throw(ArgumentError(
        "`stop_token_sequences` must be a vector or tuple of token sequences",
    ))
    isempty(sequences) && return ()
    _sampling_length(sequences, "stop_token_sequences")
    patterns = _GenerationStopSequence[]
    total = 0
    for sequence in _generation_host_stops(sequences)
        sequence isa Union{AbstractVector,Tuple} || throw(ArgumentError(
            "each `stop_token_sequences` entry must be a vector or tuple of token IDs",
        ))
        total += _sampling_length(sequence, "stop_token_sequences entry")
        total <= MAX_SAMPLING_VOCAB_SIZE || throw(ArgumentError(
            "`stop_token_sequences` exceeds the total limit of $MAX_SAMPLING_VOCAB_SIZE IDs",
        ))
        ids = Int[_generation_stop_id(id, vocab_size) for id in _generation_host_stops(sequence)]
        fallback = zeros(Int, length(ids))
        for i in 2:length(ids)
            fallback[i] = _generation_prefix(ids, fallback, fallback[i - 1], ids[i])
        end
        push!(patterns, _GenerationStopSequence(ids, fallback, 0))
    end
    return patterns
end

@inline function _generation_stop_reason!(token, stops, patterns, on_token)
    cancelled = on_token !== nothing && on_token(token) === :stop
    token in stops && return :stop_token
    for pattern in patterns
        pattern.matched = _generation_prefix(pattern.ids, pattern.fallback, pattern.matched, token)
        pattern.matched == length(pattern.ids) && return :stop_sequence
    end
    return cancelled ? :token_callback : :length
end

function _generation_result(ids, state, prompt_tokens, stop_reason, return_details)
    return_details || return ids, state
    total_tokens = length(ids)
    generated_tokens = total_tokens - prompt_tokens
    return ids, state, (; stop_reason, prompt_tokens, generated_tokens, total_tokens)
end

"""
    generate(model, ps, st, prompt_tokens; kwargs...)

Autoregressively generate token ids. The returned token vector includes the prompt.
Each step recomputes up to `model.max_seq_len` recent tokens. With GPTModel's
standard output layers, only the last position is normalized and projected
to the vocabulary. Changing the projection shape can slightly change
floating-point rounding.

At positive temperature, apply `top_k`, `top_p` and `min_p` in that order.
`min_p` retains tokens with at least this fraction of the peak probability.
Each filter defaults to `nothing`. Set `temperature=0` for greedy decoding.

Set `repetition_penalty` to a finite positive number (default `1`, disabled).
For each distinct ID in the history, divide nonnegative logits by this
penalty and multiply negative ones. Values above one discourage repeats,
and values below one encourage them. For each ID appearing `count` times,
then subtract `presence_penalty + frequency_penalty * count` once. Both
additive penalties default to zero and accept finite values in `[-2, 2]`.
Negative values encourage reuse. Nonzero penalties must remain finite
and nonzero at Float32 precision.

History includes the full prompt and all generated IDs by default. Set
`penalize_prompt=false` to count only generated IDs. A positive integer
`repetition_window=N` keeps only the most recent N IDs from that history,
independently of the model context window. These adjustments use Float32
scores before greedy selection, temperature and filtering. Eligible scores
must remain finite. Hard suppression from `min_new_tokens` takes precedence.

Set `stop_token_ids` to a single ID or a vector, tuple or set of one-based
IDs. For multi-token delimiters, use e.g. `stop_token_sequences=[[2, 3], [5, 6, 7]]`.
Use a vector or tuple of nonempty vectors or tuples, up to 1,000,000 IDs total.
Only newly generated IDs count toward a match, even across sliding windows.
The first completed stop wins and is included in the result. Both stop options
default to `nothing` and accept empty outer collections to disable them.
`on_token(id)` runs synchronously for every new ID, including the last.
Return `:stop` to finish immediately after that ID. Other returns are ignored.

Set `min_new_tokens=m` (default zero, at most `max_new_tokens`) to exclude
`stop_token_ids` from the first `m` draws, before greedy selection or any
sampling filters. These IDs first become eligible on draw `m + 1`. Only
explicit stop IDs are suppressed. With none specified this has no effect.
Stop sequences, literal strings and callbacks can still stop earlier.

The default return is `(ids, state)`. Set `return_details=true` for
`(ids, state, details)`, where `details` contains `stop_reason`, `prompt_tokens`,
`generated_tokens` and `total_tokens`. Counts include the entire prompt and
all selected IDs, even with a sliding window. Simultaneous stops are reported
in priority order: `:stop_token`, `:stop_sequence`, `:token_callback`, `:length`.
A zero generation budget returns `:length` and leaves the state unchanged.
"""
function generate(
    model,
    ps,
    st,
    prompt_tokens;
    max_new_tokens::Int=100,
    min_new_tokens=0,
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    repetition_penalty=1f0,
    presence_penalty=0f0,
    frequency_penalty=0f0,
    repetition_window=nothing,
    penalize_prompt=true,
    stop_token_ids=nothing,
    stop_token_sequences=nothing,
    on_token=nothing,
    return_details::Bool=false,
    rng::AbstractRNG=default_rng(),
    device=get_device(ps),
)
    max_new_tokens >= 0 || throw(ArgumentError(
        "`max_new_tokens` must be non-negative",
    ))

    generated = Int.(collect(prompt_tokens))
    isempty(generated) && throw(ArgumentError("`prompt_tokens` must not be empty"))
    all(id -> 1 <= id <= model.vocab_size, generated) || throw(ArgumentError(
        "prompt token id is outside 1:$(model.vocab_size)",
    ))

    stops = _generation_stops(stop_token_ids, model.vocab_size, on_token)
    suppress_until = _generation_minimum(min_new_tokens, max_new_tokens, stops, model.vocab_size)
    patterns = _generation_stop_sequences(stop_token_sequences, model.vocab_size)
    repetition = _hf_repetition_policy(repetition_penalty, repetition_window, penalize_prompt;
                                       presence_penalty, frequency_penalty)
    prompt_count = length(generated)
    reason = :length
    max_new_tokens == 0 && return _generation_result(generated, st, prompt_count, reason, return_details)
    sampling = _sampling_request(temperature, top_k, top_p, min_p)
    history = _hf_repetition_history(repetition, generated)
    st_current = st
    host = cpu_device()

    for step in 1:max_new_tokens
        context_start = max(1, length(generated) - model.max_seq_len + 1)
        context = generated[context_start:end]
        input_tokens = device(reshape(context, length(context), 1))

        logits, st_current = _generation_forward(model, input_tokens, ps, st_current)

        last_logits = vec(host(@view(logits[:, end, 1])))
        suppressed = step <= suppress_until ? stops : ()
        next_id = _generation_token(last_logits, rng, sampling, suppressed, history, model.vocab_size)

        push!(generated, next_id)
        reason = _generation_stop_reason!(next_id, stops, patterns, on_token)
        reason === :length || break
    end

    return _generation_result(generated, st_current, prompt_count, reason, return_details)
end

# Reuse the Qwen3 literal matcher and its strict/replacement UTF-8 ordering.
# We write the result separately (it includes the prompt), so retain only
# an unfinished delimiter here, not a second copy of the whole completion.
function _generation_text_piece!(pending, matcher, bytes, final, errors)
    piece = _qwen3_stream_piece!(pending, matcher, bytes, final, errors)
    if matcher !== nothing && matcher.published > 0
        deleteat!(matcher.output, 1:matcher.published)
        matcher.published = 0
    end
    return piece
end

# The ID generators already stop before the next forward and draw. Wrap
# their callback so all exit paths (including a stop sequence) share one
# final flush. A BPE token may itself end with a partial UTF-8 character.
function _generate_string(
    run, model, ps, st, tokenizer, prompt;
    add_special_tokens::Bool=false,
    decode_errors::Symbol=:replace,
    skip_special_tokens::Bool=true,
    on_text=nothing,
    stop_strings=nothing,
    kwargs...,
)
    matchers = _qwen3_text_matchers(stop_strings, nothing, 1)
    matcher = isnothing(matchers) ? nothing : only(matchers)
    prompt_ids = encode(tokenizer, prompt; add_special_tokens)
    if on_text === nothing && matcher === nothing
        result = run(model, ps, st, prompt_ids; kwargs...)
        text = decode(tokenizer, first(result); errors=decode_errors, skip_special_tokens)
        return (text, Base.tail(result)...)
    end
    decode_errors in (:strict, :replace) ||
        throw(ArgumentError("`decode_errors` must be :strict or :replace"))
    on_text === nothing || applicable(on_text, "") ||
        throw(ArgumentError("`on_text` must accept one string argument"))
    on_token = get(kwargs, :on_token, nothing)
    _generation_check_callback(on_token)

    # All built-in tokenizers decode by concatenating visible token bytes.
    # Prime the decoder without publishing the prompt. If a raw byte prompt
    # ends mid-character the next generated byte can still complete it.
    errors = decode_errors
    pending = UInt8[]
    output = IOBuffer()
    one_id = Vector{Int}(undef, 1)
    prompt_bytes = decode_bytes(tokenizer, prompt_ids; skip_special_tokens)
    write(output, _qwen3_utf8_piece!(pending, prompt_bytes; errors))
    has_output_bytes = Ref(false)
    text_stop = get(kwargs, :return_details, false) === true ? Ref(false) : nothing
    function observe(id)
        stopped = on_token !== nothing && on_token(id) === :stop
        one_id[1] = id
        bytes = decode_bytes(tokenizer, one_id; skip_special_tokens)
        # A skipped special token can stop the request without contributing
        # to a pending character. Leave its final flush to the shared exit.
        isempty(bytes) && return stopped ? :stop : nothing
        if !has_output_bytes[] && !isempty(pending)
            if !(0x80 <= first(bytes) <= 0xbf)
                # A fresh character cannot complete the prompt. Its preceding
                # replacement belongs to the prompt, outside the matcher.
                write(output, _qwen3_utf8_piece!(pending, (); errors, final=true))
            elseif matcher !== nothing && errors === :strict
                # Strict mode matches bytes before decoding. Include a character
                # completed by generation, just as replacement mode does.
                bytes = vcat(pending, bytes)
                empty!(pending)
            end
        end
        has_output_bytes[] = true
        piece = _generation_text_piece!(pending, matcher, bytes, stopped, errors)
        if !isempty(piece)
            write(output, piece)
            if on_text !== nothing && on_text(piece) === :stop
                text_stop === nothing || (text_stop[] = !stopped)
                return :stop
            end
        end
        matcher !== nothing && matcher.matched && return :stop
        return stopped ? :stop : nothing
    end
    result = run(model, ps, st, prompt_ids; kwargs..., on_token=observe)
    # Never flush an unfinished character after a matched delimiter.
    if (matcher === nothing || !matcher.matched) &&
       (!isempty(pending) || (matcher !== nothing && !isempty(matcher.output)))
        active = has_output_bytes[] ? matcher : nothing
        tail = _generation_text_piece!(pending, active, (), true, errors)
        write(output, tail)
        has_output_bytes[] && on_text !== nothing && !isempty(tail) && on_text(tail)
    end
    text = String(take!(output))
    text_stop === nothing && return text, result[2]
    details = result[3]
    if matcher !== nothing && matcher.matched
        details = merge(details, (; stop_reason=:stop_string))
    elseif details.stop_reason === :token_callback && text_stop[]
        details = merge(details, (; stop_reason=:text_callback))
    end
    return text, result[2], details
end

"""
    generate(model, ps, st, tokenizer, prompt; on_text=nothing, stop_strings=nothing, kwargs...)

String convenience overload for every `AbstractTokenizer`. Byte-based generation may
end on an incomplete UTF-8 sequence, so display decoding defaults to `:replace` while
the underlying token ids and `decode_bytes` remain lossless.

Set `on_text(piece)` to receive nonempty UTF-8 strings after `on_token(id)`.
Only new text is streamed. The returned string also includes the decoded prompt.
Return `:stop` from either callback to keep the current token and stop sampling.
Any incomplete final character is flushed as U+FFFD (possibly a final callback
after `:stop`) or raises an error with `decode_errors=:strict`. Both the stream
and return value honor `skip_special_tokens`. Streaming requires a tokenizer
with concatenative `decode_bytes`, as provided by all built-in tokenizers.

Set `stop_strings` to a nonempty UTF-8 literal or a vector or tuple of such
strings. Matching starts with newly generated text, after special-token
filtering. The first completed match wins, with longest match breaking ties.
Both `on_text` and the returned text omit the delimiter and the rest of that
token. `on_token` still receives the entire selected token ID. Possible
delimiter prefixes are held until resolved or flushed at another stop.
`nothing` and empty collections disable literal matching.

With `return_details=true`, return `(text, state, details)`. The counts are
for actual token IDs, including boundary tokens, skipped specials and any
token containing a hidden delimiter. No raw IDs are added to the text result.
`:stop_string` takes precedence over the token-level reasons. A stop from
`on_text` is `:text_callback` unless another stop takes priority. The return
value of a callback during the final flush cannot cancel a finished request.
"""
function generate(model, ps, st, tokenizer::AbstractTokenizer, prompt::AbstractString; kwargs...)
    return _generate_string(generate, model, ps, st, tokenizer, prompt; kwargs...)
end

"""
    generate_cached(model, ps, st, tokenizer, prompt; on_text=nothing, stop_strings=nothing, kwargs...)

KV-cached string generation with the same text streaming, stopping and decoding
options as [`generate`](@ref). Both dynamic and static caches support `on_text`
and `stop_strings`.
"""
function generate_cached(
    model::GPTModel,
    ps,
    st::NamedTuple,
    tokenizer::AbstractTokenizer,
    prompt::AbstractString;
    kwargs...,
)
    return _generate_string(generate_cached, model, ps, st, tokenizer, prompt; kwargs...)
end

"""String convenience overload for compiled KV-cached generation with any tokenizer."""
function generate_xla_cached!(
    decoder,
    tokenizer::AbstractTokenizer,
    prompt::AbstractString;
    add_special_tokens::Bool=false,
    decode_errors::Symbol=:replace,
    skip_special_tokens::Bool=true,
    kwargs...,
)
    generated_tokens, state = generate_xla_cached!(
        decoder,
        encode(tokenizer, prompt; add_special_tokens);
        kwargs...,
    )
    return decode(
        tokenizer,
        generated_tokens;
        errors=decode_errors,
        skip_special_tokens,
    ), state
end
