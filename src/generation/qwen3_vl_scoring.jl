function _qwen3_vl_scoring_decoder(parameters, cache::Qwen3VLKVCache)
    decode(id, parent) = _qwen3_vl_generation_decode(parameters, id, parent)
    return decode, cache
end

function _qwen3_vl_scoring_decoder(parameters, cache::Qwen3VLStaticKVCache)
    # Depth-first scoring leaves the ancestor's K/V prefix in place. Each
    # sibling overwrites the next slot before attending to that prefix. The
    # prompt's multimodal RoPE offset is common to every continuation.
    function decode(id, position)
        cache.position = position
        logits, _ = _qwen3_vl_generation_decode(parameters, id, cache)
        return logits, cache.position
    end
    return decode, cache.position
end

function _qwen3_vl_scoring_prefill(text_parameters, input_ids, rope_layout, limit,
                                   vision_features, allow_video, cache_mode)
    tokens = _qwen3_vl_token_matrix(input_ids)
    layout = _qwen3_vl_generation_rope_snapshot(rope_layout)
    contract = _qwen3_vl_generation_prompt_contract(
        text_parameters, tokens, layout, vision_features, limit; allow_video,
    )
    # The prompt contract has checked this bound, including integer overflow.
    capacity = size(tokens, 1) + (limit - 1)
    initial = _qwen3_vl_generation_cache(text_parameters, capacity, cache_mode, nothing)
    prefill, cache = _qwen3_vl_generation_prefill(
        text_parameters, tokens, layout, vision_features, initial, false, contract,
    )
    advance, root = _qwen3_vl_scoring_decoder(text_parameters, cache)
    return advance, vec(tokens), prefill.logits, root
end

function _qwen3_vl_scoring_chat_prefill(
    vision_parameters, text_parameters, tokenizer, messages, limit, cache;
    processor_spec, video_processor_spec, tools, add_vision_id,
)
    request = _qwen3_vl_prepare_chat(
        text_parameters, tokenizer, messages, limit;
        processor_spec, video_processor_spec, tools, add_vision_id, cache, vision_parameters,
    )
    features = _qwen3_vl_chat_features(vision_parameters, request.processed, limit, text_parameters)
    return _qwen3_vl_scoring_prefill(
        text_parameters, request.prompt_ids, request.rope_layout, limit,
        features, request.has_videos, cache,
    )
end

"""
    score_hf_qwen3_vl_tokens(text_parameters, input_ids, rope_layout, candidates;
                             vision_features=nothing, ranking=:sum, cache=:dynamic,
                             allow_video=false)

Score complete continuations of one Qwen3-VL prompt. Supply a nonempty list
of nonempty, one-based token ID sequences or a [`HFCandidateSet`](@ref).
Repeated candidates and prefixes of other candidates are valid. Visual prompts use the same features and
layout as [`generate_hf_qwen3_vl_tokens`](@ref).

Each entry of `results` corresponds to the same input position and contains
`token_ids`, `token_logprobs`, `logprob` and `mean_logprob`. Scores are natural
log probabilities over the full vocabulary, with no sampling or implicit EOS.
`best_index` selects the first maximum by total log probability (`ranking=:sum`)
or average per token (`ranking=:mean`). The return value also includes
`prompt_ids`, `ranking` and `decode_steps`. The latter counts distinct nonempty
proper prefixes decoded after a single prefill.

Both cache modes are local to this call. The default `cache=:dynamic` grows
the KV cache as prefixes are decoded. Use `cache=:static` to share one fixed
buffer with capacity equal to the prompt length plus the longest candidate
length minus one. The final token is scored without appending it. For repeated
calls with the same prompt, see [`prepare_hf_qwen3_vl_token_scoring`](@ref).
"""
function score_hf_qwen3_vl_tokens(
    text_parameters, input_ids, rope_layout::Qwen3VLRopeLayout, candidates;
    vision_features=nothing, ranking=:sum, cache=:dynamic, allow_video::Bool=false,
)
    mode = _hf_scoring_cache(cache)
    prepared = _hf_prepare_continuations(candidates, text_parameters.spec.vocab_size; ranking)
    advance, prompt_ids, logits, root = _qwen3_vl_scoring_prefill(
        text_parameters, input_ids, rope_layout, prepared.longest, vision_features, allow_video, mode,
    )
    return _hf_score_continuations(advance, prompt_ids, prepared, logits, root)
end

"""
    score_hf_qwen3_vl(vision_parameters, text_parameters, tokenizer, messages,
                      candidates; ranking=:sum, cache=:dynamic, ...)

Score candidate assistant replies using the chat template and media options
of [`generate_hf_qwen3_vl`](@ref). Include at least one image or video in
`messages`. [`Qwen3VLPreparedMedia`](@ref) can be reused across calls.
Each candidate may be a string or a sequence of token IDs.
Each string is encoded separately without adding special tokens. Include any
leading whitespace that belongs to the reply. All replies share the visual
features and prompt prefill. Choose `cache=:static` for a single bounded KV
buffer or keep the default `:dynamic`. See [`score_hf_qwen3_vl_tokens`](@ref)
for the ranking modes and return fields. To reuse a prompt across calls,
see [`prepare_hf_qwen3_vl_scoring`](@ref). To reuse answers across prompts,
pass a set from [`prepare_hf_candidates`](@ref).
"""
function score_hf_qwen3_vl(
    vision_parameters, text_parameters, tokenizer::HFQwen3Tokenizer, messages, candidates;
    ranking=:sum, cache=:dynamic, tools=nothing, add_vision_id::Bool=false,
    allow_fp32_vision::Bool=false,
    processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer; allow_fp32_vision)
    mode = _hf_scoring_cache(cache)
    prepared = _hf_prepare_continuations(
        candidates, text_parameters.spec.vocab_size; tokenizer, ranking,
    )
    advance, prompt_ids, logits, root = _qwen3_vl_scoring_chat_prefill(
        vision_parameters, text_parameters, tokenizer, messages, prepared.longest, mode;
        processor_spec, video_processor_spec, tools, add_vision_id,
    )
    return _hf_score_continuations(advance, prompt_ids, prepared, logits, root)
end

"""
    prepare_hf_qwen3_vl_token_scoring(text_parameters, input_ids, rope_layout;
                                      max_candidate_tokens, cache=:dynamic,
                                      vision_features=nothing, allow_video=false)

Prefill a Qwen3-VL token prompt once. Pass the result and a list of token ID
sequences to [`score_hf_continuations`](@ref) repeatedly. Each candidate may
contain up to `max_candidate_tokens` tokens, including the final scored token.
Set this positive integer to cover the longest candidate across calls.

The prompt uses the same layout and visual inputs as
[`score_hf_qwen3_vl_tokens`](@ref). With `cache=:static`, the KV buffer holds
the prompt plus `max_candidate_tokens - 1` positions. Both cache modes retain
the text parameters by reference. Prepare again after modifying the weights.
"""
function prepare_hf_qwen3_vl_token_scoring(
    text_parameters, input_ids, rope_layout::Qwen3VLRopeLayout;
    max_candidate_tokens, cache=:dynamic, vision_features=nothing, allow_video::Bool=false,
)
    mode = _hf_scoring_cache(cache)
    limit = _hf_scoring_limit(max_candidate_tokens)
    advance, prompt_ids, logits, root = _qwen3_vl_scoring_prefill(
        text_parameters, input_ids, rope_layout, limit, vision_features, allow_video, mode,
    )
    return _hf_scoring_prompt(
        advance, prompt_ids, nothing, text_parameters.spec.vocab_size, limit, logits, root,
    )
end

"""
    prepare_hf_qwen3_vl_scoring(vision_parameters, text_parameters, tokenizer,
                                messages; max_candidate_tokens, cache=:dynamic, ...)

Prepare one image or video chat for repeated calls to
[`score_hf_continuations`](@ref). Media processing, the vision pass and text
prefill happen during preparation. Each later call scores new strings or
token ID sequences from the original prompt, with the same semantics as
[`score_hf_qwen3_vl`](@ref).

Set `max_candidate_tokens` to a positive bound on the tokenized length of
each reply. The bound includes the final token. Keep the tokenizer and
text parameters unchanged while reusing the prepared prompt.
"""
function prepare_hf_qwen3_vl_scoring(
    vision_parameters, text_parameters, tokenizer::HFQwen3Tokenizer, messages;
    max_candidate_tokens, cache=:dynamic, tools=nothing, add_vision_id::Bool=false,
    allow_fp32_vision::Bool=false,
    processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer; allow_fp32_vision)
    mode = _hf_scoring_cache(cache)
    limit = _hf_scoring_limit(max_candidate_tokens)
    advance, prompt_ids, logits, root = _qwen3_vl_scoring_chat_prefill(
        vision_parameters, text_parameters, tokenizer, messages, limit, mode;
        processor_spec, video_processor_spec, tools, add_vision_id,
    )
    return _hf_scoring_prompt(
        advance, prompt_ids, tokenizer, text_parameters.spec.vocab_size, limit, logits, root,
    )
end
