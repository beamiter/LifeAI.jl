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

function _qwen3_text_stream(tokenizer, on_text; batch_size=nothing,
                            errors=:replace, skip_special_tokens=true)
    on_text === nothing && return nothing
    if batch_size === nothing
        applicable(on_text, "") || throw(ArgumentError("on_text must accept a string"))
    else
        applicable(on_text, 1, "") || throw(ArgumentError(
            "on_text must accept a column number and a string"))
    end
    pending = [UInt8[] for _ in 1:something(batch_size, 1)]
    return (; tokenizer, on_text, pending, errors, skip_special_tokens)
end

function _qwen3_emit_text!(stream, token, final, column=nothing)
    stream === nothing && return false
    (; tokenizer, on_text, pending, errors, skip_special_tokens) = stream
    buffer = pending[something(column, 1)]
    bytes = decode_bytes(tokenizer, (token,); skip_special_tokens)
    piece = _qwen3_utf8_piece!(buffer, bytes; final, errors)
    isempty(piece) && return false
    emit(s) = column === nothing ? on_text(s) : on_text(column, s)
    emit(piece) === :stop || return false
    # A stop applies to the whole selected token. Its remaining bytes now
    # form the end of the completion, even if it ended mid-character.
    isempty(buffer) || emit(_qwen3_utf8_piece!(buffer, (); final=true, errors))
    return true
end

# Dense sessions have always ignored the return value of on_token. Preserve
# that contract while allowing the new text callback to finish a response.
function _qwen3_session_notify!(on_token, stream, token, stops, at_limit)
    on_token === nothing || on_token(token)
    eos = token in stops
    stopped = _qwen3_emit_text!(stream, token, eos || at_limit)
    return eos ? :eos : stopped ? :callback : :length
end
