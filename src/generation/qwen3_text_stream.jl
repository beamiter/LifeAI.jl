# Tokens are byte sequences. Only the last character can still change when
# more bytes arrive. Match Julia's String iteration even for overlong and
# out-of-range encodings, so :replace agrees with a single decode of all IDs.
function _qwen3_utf8_piece!(pending::Vector{UInt8}, bytes;
                            final::Bool=false, errors::Symbol=:replace)
    append!(pending, bytes)
    n = length(pending)
    n == 0 && return ""
    if !final
        i = n
        while i > 1 && n - i < 3 && 0x80 <= pending[i] <= 0xbf
            i -= 1
        end
        width = leading_ones(pending[i])
        if 2 <= width <= 4 && n - i + 1 < width
            # Keep at most three bytes. Emit any complete prefix immediately.
            i == 1 && return ""
            piece = _decode_utf8(pending[1:i-1]; errors)
            deleteat!(pending, 1:i-1)
            return piece
        end
    end
    piece = _decode_utf8(pending; errors)
    empty!(pending)
    return piece
end

# KMP prefix lengths let a failed partial match fall back to an overlapping
# prefix without rescanning the response. Share these tables across columns.
struct _Qwen3StopPattern
    literal::String
    fallback::Vector{Int}
end

function _qwen3_stop_patterns(strings, label)
    strings === nothing && return _Qwen3StopPattern[]
    strings isa AbstractString && (strings = (strings,))
    strings isa Union{AbstractVector,Tuple} || throw(ArgumentError(
        "$label must be a string, vector or tuple of strings"))
    patterns = _Qwen3StopPattern[]
    for s in strings
        s isa AbstractString && !isempty(s) && isvalid(s) || throw(ArgumentError(
            "$label requires nonempty valid UTF-8 strings"))
        literal = String(s)
        bytes = codeunits(literal)
        fallback = zeros(Int, length(bytes))
        k = 0
        for i in 2:length(bytes)
            while k > 0 && bytes[k+1] != bytes[i]
                k = fallback[k]
            end
            k += bytes[k+1] == bytes[i]
            fallback[i] = k
        end
        push!(patterns, _Qwen3StopPattern(literal, fallback))
    end
    return patterns
end

mutable struct _Qwen3TextMatcher
    patterns::Vector{_Qwen3StopPattern}
    progress::Vector{Int}
    output::Vector{UInt8}
    published::Int
    matched::Bool
end

function _qwen3_text_matchers(strings, overrides, count)
    strings === nothing && overrides === nothing && return nothing
    shared = _qwen3_stop_patterns(strings, "stop_strings")
    if overrides !== nothing
        overrides isa AbstractVector && length(overrides) == count || throw(ArgumentError(
            "stop_strings_by_request must be a vector with one entry per batch column"))
        Base.require_one_based_indexing(overrides)
    end
    matchers = map(1:count) do b
        entry = overrides === nothing ? nothing : overrides[b]
        patterns = entry === nothing ? shared :
            _qwen3_stop_patterns(entry, "stop_strings_by_request[$b]")
        isempty(patterns) ? nothing :
            _Qwen3TextMatcher(patterns, zeros(Int, length(patterns)), UInt8[], 0, false)
    end
    return all(isnothing, matchers) ? nothing : matchers
end

# The first match to finish wins. When several end together remove the longest.
# Until then withhold only the suffix that could still become a stop string.
function _qwen3_filter_stops!(m::_Qwen3TextMatcher, bytes, final)
    for byte in bytes
        push!(m.output, byte)
        hit = 0
        for (i, pattern) in enumerate(m.patterns)
            literal = codeunits(pattern.literal)
            k = m.progress[i]
            while k > 0 && literal[k+1] != byte
                k = pattern.fallback[k]
            end
            k += literal[k+1] == byte
            m.progress[i] = k
            k == length(literal) && (hit = max(hit, k))
        end
        if hit > 0
            resize!(m.output, length(m.output) - hit)
            m.matched = true
            break
        end
    end
    start = m.published + 1
    held = final || m.matched ? 0 : maximum(m.progress)
    m.published = length(m.output) - held
    return @view m.output[start:m.published]
end

function _qwen3_text_stream(tokenizer, on_text; batch_size=nothing, stop_strings=nothing,
                            stop_strings_by_request=nothing, errors=:replace, skip_special_tokens=true)
    count = something(batch_size, 1)
    matchers = _qwen3_text_matchers(stop_strings, stop_strings_by_request, count)
    on_text === nothing && matchers === nothing && return nothing
    if on_text !== nothing && batch_size === nothing
        applicable(on_text, "") || throw(ArgumentError("on_text must accept a string"))
    elseif on_text !== nothing
        applicable(on_text, 1, "") || throw(ArgumentError(
            "on_text must accept a column number and a string"))
    end
    pending = [UInt8[] for _ in 1:count]
    return (; tokenizer, on_text, pending, errors, skip_special_tokens, matchers)
end

_qwen3_matcher(stream, b) =
    stream === nothing || stream.matchers === nothing ? nothing : stream.matchers[b]

function _qwen3_stream_piece!(buffer, matcher, bytes, final, errors)
    matcher === nothing && return _qwen3_utf8_piece!(buffer, bytes; final, errors)
    if errors === :strict
        # Discard the rest of a matched token before validating the visible
        # bytes. It can end halfway through a character after the delimiter.
        visible = _qwen3_filter_stops!(matcher, bytes, final)
        return _qwen3_utf8_piece!(buffer, visible; final=final || matcher.matched, errors)
    end
    # In replacement mode the user can match U+FFFD itself.
    piece = _qwen3_utf8_piece!(buffer, bytes; final, errors)
    return String(_qwen3_filter_stops!(matcher, codeunits(piece), final))
end

function _qwen3_emit_text!(stream, token, final, column=nothing)
    stream === nothing && return nothing
    (; tokenizer, on_text, pending, errors, skip_special_tokens) = stream
    b = something(column, 1)
    buffer = pending[b]
    matcher = _qwen3_matcher(stream, b)
    bytes = decode_bytes(tokenizer, (token,); skip_special_tokens)
    piece = _qwen3_stream_piece!(buffer, matcher, bytes, final, errors)
    emit(s) = column === nothing ? on_text(s) : on_text(column, s)
    stopped = on_text !== nothing && !isempty(piece) && emit(piece) === :stop
    matcher !== nothing && matcher.matched && return :stop_string
    stopped || return nothing
    # Callback stops retain the selected token, including any bytes held
    # for an unfinished character or a possible delimiter.
    if !final
        tail = _qwen3_stream_piece!(buffer, matcher, (), true, errors)
        isempty(tail) || emit(tail)
        matcher !== nothing && matcher.matched && return :stop_string
    end
    return :callback
end

function _qwen3_completion(tokenizer, ids, stream, b=1; errors=:replace, skip_special_tokens=true)
    matcher = _qwen3_matcher(stream, b)
    matcher === nothing && return decode(tokenizer, ids; errors, skip_special_tokens)
    # Transfer ownership of the already filtered bytes at the end of generation.
    return String(matcher.output)
end

function _qwen3_decoded_text(tokenizer, prompt_ids, ids, token_ids, stream, b=1;
                              errors, skip_special_tokens)
    completion = _qwen3_completion(tokenizer, ids, stream, b; errors, skip_special_tokens)
    matcher = _qwen3_matcher(stream, b)
    text = if matcher !== nothing && matcher.matched
        decode(tokenizer, prompt_ids; errors, skip_special_tokens) * completion
    else
        decode(tokenizer, token_ids; errors, skip_special_tokens)
    end
    return (; completion, text)
end

# Dense sessions have always ignored the return value of on_token. Preserve
# that contract while allowing the new text callback to finish a response.
function _qwen3_session_notify!(on_token, stream, token, stops, at_limit)
    on_token === nothing || on_token(token)
    eos = token in stops
    reason = _qwen3_emit_text!(stream, token, eos || at_limit)
    return eos ? :eos : something(reason, :length)
end

# Flush pending UTF-8 and stop-string prefixes at the end of a sequence.
# EOS, matched delimiters and callback stops retain their existing priority.
function _qwen3_session_notify!(on_token, stream, token, stops, at_limit, cursor)
    finished = _hf_advance_sequence!(cursor, token)
    reason = _qwen3_session_notify!(on_token, stream, token, stops, at_limit || finished)
    return finished && reason === :length ? :sequence : reason
end
