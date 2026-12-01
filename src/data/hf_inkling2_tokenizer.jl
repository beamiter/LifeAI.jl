struct HFInkling2Tokenizer <: AbstractTokenizer
    bpe::HFFlintTokenizer
end

load_hf_inkling2_tokenizer(path::AbstractString) = HFInkling2Tokenizer(
    _load_hf_byte_bpe_tokenizer(path; ignore_merges=true, bos_token="<|begin_of_text|>"),
)

vocab_size(t::HFInkling2Tokenizer) = vocab_size(t.bpe)
special_token_id(t::HFInkling2Tokenizer, name) = special_token_id(t.bpe, name)
decode_bytes(t::HFInkling2Tokenizer, ids; kwargs...) = decode_bytes(t.bpe, ids; kwargs...)
decode(t::HFInkling2Tokenizer, ids; kwargs...) = decode(t.bpe, ids; kwargs...)
encode(t::HFInkling2Tokenizer, input::AbstractString; add_special_tokens::Bool=false) =
    _encode_hf_byte_bpe(t.bpe, input; ignore_merges=true)

const _INKLING2_EFFORT = Dict(
    "none" => 0.0, "minimal" => 0.1, "low" => 0.2, "medium" => 0.7,
    "high" => 0.9, "xhigh" => 0.99, "max" => 0.99,
)

function _inkling2_effort(value)
    if value isa AbstractString || value isa Symbol
        value = get(_INKLING2_EFFORT, strip(String(value)), nothing)
    end
    value isa Real && !(value isa Bool) && 0 <= value <= 0.99 ||
        throw(ArgumentError("reasoning_effort must be a named level or a number in [0, 0.99]"))
    return iszero(value) ? "0" : string(Float64(value))
end

"""
    apply_inkling2_chat_template(tokenizer, messages; reasoning_effort="high", image_tokens=Int[])

Render system, user and assistant turns. A content list can contain text
parts and user image parts. Pass the number of visual tokens for each image
in encounter order via `image_tokens`. The official template ends at the
last complete turn, allowing the model to emit the next role and content type.
"""
function apply_inkling2_chat_template(::HFInkling2Tokenizer, messages; reasoning_effort="high",
        image_tokens=Int[])
    buffer = IOBuffer()
    effort = _inkling2_effort(reasoning_effort)
    emit_effort() = print(buffer, "<|message_system|><|content_text|>Thinking effort level: ",
        effort, "<|end_message|>")
    effort_emitted = false
    image = 0
    for message in messages
        role = _hf_message_value(message, :role; required=true)
        role_token = role == "assistant" ? "model" : role
        role in ("system", "user", "assistant", "tool") ||
            throw(ArgumentError("unsupported Inkling 2 role: $role"))
        if role != "system" && !effort_emitted
            emit_effort()
            effort_emitted = true
        end
        header = "<|message_$role_token|>"
        if role in ("assistant", "tool")
            header *= _hf_message_value(message, :name; default="")
        end
        reasoning = _hf_message_value(message, :reasoning_content; default="")
        role == "assistant" && !isempty(reasoning) &&
            print(buffer, header, "<|content_thinking|>", reasoning, "<|end_message|>")
        content = _hf_message_value(message, :content; default="")
        parts = content isa AbstractString ? (content,) : something(content, ())
        for part in parts
            kind = part isa AbstractString ? "text" : _hf_message_value(part, :type; default="text")
            if kind in ("text", "input_text")
                value = part isa AbstractString ? part : _hf_message_value(part, :text; default="")
                if !(role == "assistant" && isempty(value) && !isempty(reasoning))
                    print(buffer, header, "<|content_text|>", value, "<|end_message|>")
                end
            elseif kind in ("image", "input_image", "image_url")
                image += 1
                role in ("user", "tool") && image <= length(image_tokens) ||
                    throw(ArgumentError("image parts require corresponding visual tokens in user or tool turns"))
                count = _strict_host_int(image_tokens[image], "Inkling 2 image token count")
                count > 0 || throw(ArgumentError("Inkling 2 image token count must be positive"))
                print(buffer, header, "<|content_image|>", "<|unused_200054|>"^count, "<|end_message|>")
            else
                throw(ArgumentError("unsupported Inkling 2 content type: $kind"))
            end
        end
        role == "assistant" && print(buffer, "<|content_model_end_sampling|>")
    end
    effort_emitted || emit_effort()
    image == length(image_tokens) || throw(ArgumentError("unused Inkling 2 image token counts"))
    return String(take!(buffer))
end
