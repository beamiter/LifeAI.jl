# All branches share the prefill. Dynamic decode returns a new cache, so scoring
# a descendant cannot change the state needed by its siblings.
function _qwen3_vl_score_prepared(text_parameters, input_ids, rope_layout, prepared,
                                  vision_features, allow_video)
    tokens = _qwen3_vl_token_matrix(input_ids)
    layout = _qwen3_vl_generation_rope_snapshot(rope_layout)
    contract = _qwen3_vl_generation_prompt_contract(
        text_parameters, tokens, layout, vision_features, prepared.longest; allow_video,
    )
    initial = init_qwen3_vl_kv_cache(text_parameters; batch_size=1)
    prefill, cache = _qwen3_vl_generation_prefill(
        text_parameters, tokens, layout, vision_features, initial, false, contract,
    )
    decode(id, parent) = _qwen3_vl_generation_decode(text_parameters, id, parent)
    return _hf_score_continuations(decode, vec(copy(tokens)), prepared, prefill.logits, cache)
end

"""
    score_hf_qwen3_vl_tokens(text_parameters, input_ids, rope_layout, candidates;
                             vision_features=nothing, ranking=:sum, allow_video=false)

Score complete continuations of one Qwen3-VL prompt. Supply a nonempty list
of nonempty, one-based token ID sequences. Repeated candidates and prefixes
of other candidates are valid. Visual prompts use the same features and
layout as [`generate_hf_qwen3_vl_tokens`](@ref).

Each entry of `results` corresponds to the same input position and contains
`token_ids`, `token_logprobs`, `logprob` and `mean_logprob`. Scores are natural
log probabilities over the full vocabulary, with no sampling or implicit EOS.
`best_index` selects the first maximum by total log probability (`ranking=:sum`)
or average per token (`ranking=:mean`). The return value also includes
`prompt_ids`, `ranking` and `decode_steps`. The latter counts distinct nonempty
proper prefixes decoded after a single prefill.
"""
function score_hf_qwen3_vl_tokens(
    text_parameters, input_ids, rope_layout::Qwen3VLRopeLayout, candidates;
    vision_features=nothing, ranking=:sum, allow_video::Bool=false,
)
    prepared = _hf_prepare_continuations(candidates, text_parameters.spec.vocab_size; ranking)
    return _qwen3_vl_score_prepared(
        text_parameters, input_ids, rope_layout, prepared, vision_features, allow_video,
    )
end

"""
    score_hf_qwen3_vl(vision_parameters, text_parameters, tokenizer, messages,
                      candidates; ranking=:sum, ...)

Score candidate assistant replies using the chat template and media options
of [`generate_hf_qwen3_vl`](@ref). Include at least one image or video in
`messages`. [`Qwen3VLPreparedMedia`](@ref) can be reused across calls.
Each candidate may be a string or a sequence of token IDs.
Each string is encoded separately without adding special tokens. Include any
leading whitespace that belongs to the reply. All replies share the visual
features and prompt prefill. See [`score_hf_qwen3_vl_tokens`](@ref) for the
ranking modes and return fields.
"""
function score_hf_qwen3_vl(
    vision_parameters, text_parameters, tokenizer::HFQwen3Tokenizer, messages, candidates;
    ranking=:sum, tools=nothing, add_vision_id::Bool=false, allow_fp32_vision::Bool=false,
    processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer; allow_fp32_vision)
    prepared = _hf_prepare_continuations(
        candidates, text_parameters.spec.vocab_size; tokenizer, ranking,
    )
    request = _qwen3_vl_prepare_chat(
        text_parameters, tokenizer, messages, prepared.longest;
        processor_spec, video_processor_spec, tools, add_vision_id, vision_parameters,
    )
    features = _qwen3_vl_chat_features(
        vision_parameters, request.processed, prepared.longest, text_parameters,
    )
    return _qwen3_vl_score_prepared(
        text_parameters, request.prompt_ids, request.rope_layout, prepared,
        features, request.has_videos,
    )
end
