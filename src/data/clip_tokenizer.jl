using ChainRulesCore: ignore_derivatives

function _clip_prompts(prompts)
    prompts isa AbstractString && return [prompts]
    prompts isa AbstractVector{<:AbstractString} && !isempty(prompts) ||
        throw(ArgumentError("expected a string or a nonempty vector of strings"))
    return prompts
end

"""
    clip_tokenize(tokenizer, prompts; max_length, truncate=false)

Encode a string or a vector of strings using a LifeAI byte or byte-BPE tokenizer.
Return `(; ids, mask)` matrices (sequence, batch), including BOS and EOS.
Pad on the right up to the longest sequence in the batch. A true mask entry
is visible. Empty strings produce BOS and EOS for unconditional diffusion.
Overlong prompts raise an error unless `truncate=true`, which drops trailing
tokens before appending EOS. The cut may split a UTF-8 character.
"""
function clip_tokenize(tokenizer::Union{ByteTokenizer,ByteBPETokenizer}, prompts;
                       max_length, truncate::Bool=false)
    limit = _transformer_positive_host_int(max_length, "max_length")
    limit >= 2 || throw(ArgumentError("max_length must accommodate BOS and EOS"))
    bos, eos, pad = map(name -> special_token_id(tokenizer, name), (:bos, :eos, :pad))
    any(isnothing, (bos, eos, pad)) &&
        throw(ArgumentError("the tokenizer must define BOS, EOS and PAD"))
    sequences = map(_clip_prompts(prompts)) do prompt
        ids = encode(tokenizer, prompt)
        if length(ids) > limit - 2
            truncate || throw(ArgumentError("prompt exceeds max_length including BOS and EOS"))
            resize!(ids, limit - 2)
        end
        ids
    end
    len = maximum(length, sequences) + 2
    ids = fill(pad, len, length(sequences))
    mask = fill(false, size(ids))
    for (b, seq) in enumerate(sequences)
        last = length(seq) + 2
        ids[1, b] = bos
        ids[2:last-1, b] = seq
        ids[last, b] = eos
        mask[1:last, b] .= true
    end
    return (; ids, mask)
end

"""
    clip_text_condition(model, tokenizer, prompts, ps, st; truncate=false)

Return a `(; tokens, mask)` condition for [`TextDiT`](@ref) and the updated CLIP
state. Gradients can flow into the text tower. For frozen conditioning, call
this outside the training gradient with a test-mode state and reuse the result.
"""
function clip_text_condition(model::CLIP, tokenizer, prompts, ps, st; truncate::Bool=false)
    batch = ignore_derivatives() do
        vocab_size(tokenizer) == model.vocab_size ||
            throw(DimensionMismatch("tokenizer and CLIP vocabulary sizes differ"))
        clip_tokenize(tokenizer, prompts; max_length=model.max_length, truncate)
    end
    features, next = clip_encode_text(model, batch.ids, batch.mask, ps, st)
    return (; tokens=features.tokens, mask=batch.mask), next
end
