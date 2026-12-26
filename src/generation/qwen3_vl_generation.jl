using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, default_rng

function _qwen3_vl_sampling_policy(vocab_size::Int; strategy, temperature, top_k, top_p, min_p,
    repetition_penalty, presence_penalty, frequency_penalty, repetition_window, penalize_prompt,
    top_logprobs, token_policy)
    repetition = _hf_repetition_policy(repetition_penalty, repetition_window, penalize_prompt;
        presence_penalty, frequency_penalty)
    top_logprobs = _hf_logprob_count(top_logprobs, vocab_size)
    strategy === :greedy || strategy === :sample || throw(ArgumentError(
        "Qwen3-VL strategy must be :greedy or :sample",
    ))
    if strategy === :greedy
        (temperature === nothing && top_k === nothing && top_p === nothing && min_p === nothing) ||
            throw(ArgumentError("sampling options require strategy=:sample"))
        return (; strategy, temperature, top_k, top_p, min_p, repetition, top_logprobs, token_policy)
    end

    sampling = _hf_sampling_options(
        temperature === nothing ? 1f0 : temperature,
        top_k === nothing ? vocab_size : top_k,
        top_p === nothing ? 1f0 : top_p;
        min_p,
    )
    return (; strategy, sampling..., repetition, top_logprobs, token_policy)
end

function _qwen3_vl_generation_draws(requested, sample_uniforms, capture_distribution, has_sampling)
    has_sampling || (sample_uniforms === nothing && !capture_distribution) ||
        throw(ArgumentError("sampling options require strategy=:sample"))
    # Own the draw sequence before vision computation or an existing cache is
    # reset. Preserve explicit Float64 thresholds at their original precision.
    uniforms = sample_uniforms === nothing ? nothing : collect(sample_uniforms)
    if uniforms !== nothing
        uniforms isa AbstractVector || throw(ArgumentError(
            "sample_uniforms must be a one-dimensional sequence",
        ))
        length(uniforms) >= requested || throw(ArgumentError(
            "sample_uniforms must contain at least max_new_tokens values",
        ))
        all(value -> value isa Real && !(value isa Bool) &&
            isfinite(value) && 0 <= value < 1, uniforms) || throw(ArgumentError(
                "sample_uniforms values must be finite and in [0, 1)",
            ))
    end
    return uniforms
end

function _qwen3_vl_generation_sampling(vocab_size, requested, stops;
    strategy, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty,
    repetition_window, penalize_prompt, top_logprobs, allowed_token_ids, allowed_token_sequences,
    logit_bias, sample_uniforms, capture_distribution)
    token_policy = _hf_token_policy(vocab_size; allowed_token_ids, allowed_token_sequences, logit_bias)
    cursor = _hf_sequence_cursor(token_policy, requested, stops)
    policy = _qwen3_vl_sampling_policy(vocab_size; strategy, temperature, top_k, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
        penalize_prompt, top_logprobs, token_policy)
    uniforms = _qwen3_vl_generation_draws(requested, sample_uniforms, capture_distribution,
        strategy === :sample)
    return (; policy..., uniforms, cursor)
end

function _qwen3_vl_generation_stop_ids(parameters, stop_token_ids)
    raw = if stop_token_ids === nothing
        if hasproperty(parameters, :checkpoint)
            checkpoint = parameters.checkpoint
            (
                _qwen3_vl_checkpoint_token_id(
                    checkpoint.eos_token_id,
                    checkpoint.text.vocab_size,
                    "eos_token_id",
                ),
                _qwen3_vl_checkpoint_token_id(
                    checkpoint.bos_token_id,
                    checkpoint.text.vocab_size,
                    "bos_token_id",
                ),
            )
        else
            ()
        end
    else
        stop_token_ids
    end
    stops = Set(_strict_host_int_array(raw, "Qwen3-VL stop token id"))
    all(id -> 1 <= id <= parameters.spec.vocab_size, stops) || throw(
        ArgumentError("Qwen3-VL stop token id is outside the vocabulary"),
    )
    return stops
end

function _qwen3_vl_token_stop_reason(token, stops, on_token, cache, stream, at_limit,
                                     cursor, column=nothing)
    try
        finished = _hf_advance_sequence!(cursor, token)
        action = if on_token !== nothing
            column === nothing ? on_token(token) : on_token(column, token)
        end
        eos = token in stops
        final = eos || at_limit || finished || action === :stop
        reason = _qwen3_emit_text!(stream, token, final, column)
        eos && return :eos
        reason !== nothing && return reason
        action === :stop && return :callback
        return finished ? :sequence : nothing
    catch
        # Batch prefixes are published only after the whole loop succeeds.
        # Single-request static caches advance on every decode.
        cache isa Qwen3VLStaticKVCache && reset_qwen3_vl_static_kv_cache!(cache)
        rethrow()
    end
end

function _qwen3_vl_generation_validate_existing_cache(
    text_parameters,
    cache::Qwen3VLStaticKVCache,
)
    # Validation reuses a seen-storage vector internally. Give it a metadata
    # wrapper so rejected generation requests do not modify even bookkeeping
    # fields on the caller's cache. K/V tensors are never copied or written.
    validation_cache = Qwen3VLStaticKVCache(
        cache.layers, cache.position, cache.rope_delta, cache.batch_size,
        cache.capacity,
    )
    _validate_qwen3_vl_static_kv_cache(text_parameters, validation_cache)
    return nothing
end

function _qwen3_vl_generation_preflight(
    text_parameters,
    stop_token_ids,
    max_new_tokens,
    cache::Union{Symbol,Qwen3VLStaticKVCache},
    static_capacity,
    decode_errors::Symbol,
)
    requested = _strict_host_int(max_new_tokens, "max_new_tokens")
    requested >= 0 || throw(ArgumentError(
        "max_new_tokens must be non-negative",
    ))
    decode_errors in (:strict, :replace) || throw(ArgumentError(
        "decode_errors must be :strict or :replace",
    ))

    normalized_capacity = if cache isa Qwen3VLStaticKVCache
        static_capacity === nothing || throw(ArgumentError(
            "static_capacity cannot be supplied with an existing static cache",
        ))
        _qwen3_vl_generation_validate_existing_cache(text_parameters, cache)
        nothing
    elseif cache === :dynamic
        static_capacity === nothing || throw(ArgumentError(
            "static_capacity is only valid when cache=:static",
        ))
        nothing
    elseif cache === :static
        if static_capacity === nothing
            nothing
        else
            capacity = _strict_host_int(static_capacity, "static_capacity")
            1 <= capacity <= text_parameters.spec.max_position_embeddings ||
                throw(ArgumentError(
                    "static_capacity must be within max_position_embeddings",
                ))
            capacity
        end
    else
        throw(ArgumentError(
            "Qwen3-VL cache must be :dynamic, :static, or Qwen3VLStaticKVCache",
        ))
    end

    stops = _qwen3_vl_generation_stop_ids(text_parameters, stop_token_ids)
    return (;
        stops,
        static_capacity=normalized_capacity,
        max_new_tokens=requested,
        cache_mode=cache isa Qwen3VLStaticKVCache ? :static : cache,
    )
end

function _qwen3_vl_generation_limits(
    spec::Qwen3VLTextSpec,
    prompt_length::Int,
    max_new_tokens::Int,
)
    max_new_tokens >= 0 || throw(ArgumentError(
        "max_new_tokens must be non-negative",
    ))
    prompt_length > 0 || throw(ArgumentError(
        "Qwen3-VL prompt must contain at least one token",
    ))
    decode_appends = max(0, max_new_tokens - 1)
    processed = try
        Base.Checked.checked_add(prompt_length, decode_appends)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError("Qwen3-VL generation length exceeds Int capacity"))
    end
    processed <= spec.max_position_embeddings || throw(ArgumentError(
        "Qwen3-VL prompt plus generated context exceeds max_position_embeddings",
    ))
    return processed
end

function _qwen3_vl_generation_prompt_preflight(
    text_parameters,
    prompt_ids,
    max_new_tokens::Int,
    static_capacity,
)
    required_capacity = _qwen3_vl_generation_limits(
        text_parameters.spec,
        length(prompt_ids),
        max_new_tokens,
    )
    all(id -> 1 <= id <= text_parameters.spec.vocab_size, prompt_ids) || throw(
        ArgumentError("Qwen3-VL input_ids contain an out-of-vocabulary id"),
    )
    static_capacity === nothing || static_capacity >= required_capacity ||
        throw(ArgumentError(
            "static_capacity is smaller than the processed generation context",
        ))
    return required_capacity
end

function _qwen3_vl_generation_rope_snapshot(
    rope_layout::Qwen3VLRopeLayout,
)
    return Qwen3VLRopeLayout(
        copy(rope_layout.position_ids),
        copy(rope_layout.rope_deltas),
        copy(rope_layout.visual_mask),
        copy(rope_layout.attention_mask),
    )
end

function _qwen3_vl_generation_mrope_horizon_preflight(
    text_parameters,
    tokens,
    rope_layout::Qwen3VLRopeLayout,
    max_new_tokens::Int,
)
    spec = text_parameters.spec
    sequence_length, batch_size = size(tokens)
    batch_size == 1 || throw(ArgumentError(
        "Qwen3-VL generation currently supports batch size one",
    ))
    0 < sequence_length <= spec.max_position_embeddings || throw(ArgumentError(
        "Qwen3-VL prompt length is outside the decoder context",
    ))
    all(id -> 1 <= id <= spec.vocab_size, tokens) || throw(ArgumentError(
        "Qwen3-VL input_ids contain an out-of-vocabulary id",
    ))
    visual_mask = rope_layout.visual_mask
    size(visual_mask) == size(tokens) || throw(DimensionMismatch(
        "Qwen3-VL visual mask does not match input_ids",
    ))
    eltype(visual_mask) <: Bool || throw(ArgumentError(
        "Qwen3-VL visual_mask must contain Bool values",
    ))
    rope_deltas = _qwen3_vl_prompt_rope_deltas(
        spec,
        rope_layout,
        sequence_length,
        batch_size,
    )
    if max_new_tokens >= 1
        # Decode rotary coordinates start at sequence_length + rope_delta,
        # independently of the physical cache length. Compare the exclusive
        # end exactly, including single-token generation.
        rope_end = BigInt(sequence_length) + only(rope_deltas) +
            max_new_tokens - 1
        rope_end <= spec.max_position_embeddings || throw(ArgumentError(
            "Qwen3-VL generated mRoPE coordinates exceed max_position_embeddings",
        ))
    end
    return rope_deltas
end

function _qwen3_vl_generation_prompt_contract(
    text_parameters,
    tokens,
    rope_layout::Qwen3VLRopeLayout,
    vision_features,
    max_new_tokens::Int;
    allow_video::Bool=false,
)
    spec = text_parameters.spec
    rope_deltas = _qwen3_vl_generation_mrope_horizon_preflight(
        text_parameters,
        tokens,
        rope_layout,
        max_new_tokens,
    )
    sequence_length = size(tokens, 1)
    visual_mask = rope_layout.visual_mask

    # Visual placeholders already occupy positions in the expanded prompt.
    # Count them once, just like text tokens, in the physical cache budget.
    _qwen3_vl_generation_limits(spec, sequence_length, max_new_tokens)
    # A zero-token request deliberately skips both vision and text prefill.
    # Its prompt layout is still part of the public input contract, but vision
    # features are not required because they would never be consumed.
    max_new_tokens == 0 && return nothing
    all(rope_layout.attention_mask) || throw(ArgumentError(
        "Qwen3-VL cached generation currently requires an all-ones attention mask",
    ))
    checkpoint_token_ids = _qwen3_vl_prompt_visual_token_contract(
        text_parameters,
        tokens,
        visual_mask,
        rope_layout.attention_mask;
        allow_video,
    )
    vision_sources = if vision_features === nothing
        any(visual_mask) && throw(ArgumentError(
            "Qwen3-VL visual placeholders require vision features",
        ))
        (;
            visual_embeddings=nothing,
            deepstack=(),
            deepstack_features=(),
        )
    else
        deepstack = vision_features.deepstack
        length(deepstack) == 3 || throw(DimensionMismatch(
            "Qwen3-VL generation prefill requires exactly three DeepStack features",
        ))
        deepstack_features = ntuple(index -> deepstack[index], 3)
        visual_embeddings = vision_features.visual_embeddings
        visual_embeddings isa AbstractMatrix || throw(ArgumentError(
            "Qwen3-VL visual_embeddings must be a matrix",
        ))
        visual_count = count(visual_mask)
        size(visual_embeddings, 2) == visual_count || throw(DimensionMismatch(
            "Qwen3-VL main visual feature count does not match image placeholders",
        ))
        size(visual_embeddings, 1) == spec.hidden_size || throw(DimensionMismatch(
            "Qwen3-VL visual feature width does not match text hidden size",
        ))

        expected_shape = (spec.hidden_size, visual_count)
        for index in 1:min(3, spec.num_hidden_layers)
            feature = deepstack_features[index]
            feature isa AbstractMatrix || throw(ArgumentError(
                "Qwen3-VL deepstack[$index] must be a matrix",
            ))
            size(feature) == expected_shape || throw(DimensionMismatch(
                "Qwen3-VL DeepStack feature shape does not match visual positions",
            ))
        end
        _validate_qwen3_vl_text_feature_residency(
            text_parameters,
            (; visual_embeddings, deepstack=deepstack_features),
        )
        (; visual_embeddings, deepstack, deepstack_features)
    end
    return _qwen3_vl_seal_generation_prompt_contract(
        text_parameters,
        tokens,
        rope_layout,
        vision_features,
        vision_sources,
        only(rope_deltas),
        checkpoint_token_ids,
    )
end

function _qwen3_vl_generation_cache(
    text_parameters,
    required_capacity::Int,
    cache_mode::Symbol,
    static_capacity,
)
    if cache_mode === :dynamic
        static_capacity === nothing || throw(ArgumentError(
            "static_capacity is only valid when cache=:static",
        ))
        return init_qwen3_vl_kv_cache(text_parameters; batch_size=1)
    elseif cache_mode === :static
        capacity = if static_capacity === nothing
            required_capacity
        else
            _strict_host_int(static_capacity, "static_capacity")
        end
        capacity >= required_capacity || throw(ArgumentError(
            "static_capacity is smaller than the processed generation context",
        ))
        return init_qwen3_vl_static_kv_cache(
            text_parameters;
            capacity,
            batch_size=1,
        )
    end
    throw(ArgumentError("Qwen3-VL cache must be :dynamic or :static"))
end

function _qwen3_vl_generation_existing_capacity(cache, required_capacity::Int)
    if cache isa Qwen3VLStaticKVCache
        cache.capacity >= required_capacity || throw(ArgumentError(
            "existing static cache is smaller than the processed generation context",
        ))
    end
    return nothing
end

function _qwen3_vl_generation_cache(
    text_parameters,
    required_capacity::Int,
    cache::Qwen3VLStaticKVCache,
    static_capacity,
)
    static_capacity === nothing || throw(ArgumentError(
        "static_capacity cannot be supplied with an existing static cache",
    ))
    _qwen3_vl_generation_validate_existing_cache(text_parameters, cache)
    _qwen3_vl_generation_existing_capacity(cache, required_capacity)
    # Called only after the complete prompt contract has passed. The new
    # request reuses allocations and starts from an empty logical prefix.
    return reset_qwen3_vl_static_kv_cache!(cache)
end

function _qwen3_vl_generation_prefill(
    text_parameters,
    tokens,
    rope_layout,
    vision_features,
    cache::Qwen3VLKVCache,
    capture_prefill_states::Bool,
    contract::_Qwen3VLGenerationPromptContract,
)
    prefill_result, updated_cache = _qwen3_vl_text_prefill_cached_prevalidated(
        text_parameters,
        tokens,
        rope_layout;
        vision_features,
        cache,
        contract,
        capture_input_embeddings=capture_prefill_states,
        capture_final_hidden=capture_prefill_states,
    )
    return _qwen3_vl_generation_prefill_result(
        prefill_result,
        capture_prefill_states,
    ), updated_cache
end

function _qwen3_vl_generation_prefill(
    text_parameters,
    tokens,
    rope_layout,
    vision_features,
    cache::Qwen3VLStaticKVCache,
    capture_prefill_states::Bool,
    contract::_Qwen3VLGenerationPromptContract,
)
    prefill_result, updated_cache = _qwen3_vl_text_prefill_static_prevalidated(
        text_parameters,
        tokens,
        rope_layout;
        vision_features,
        cache,
        contract,
        capture_input_embeddings=capture_prefill_states,
        capture_final_hidden=capture_prefill_states,
    )
    return _qwen3_vl_generation_prefill_result(
        prefill_result,
        capture_prefill_states,
    ), updated_cache
end

function _qwen3_vl_generation_prefill_result(
    prefill_result::Qwen3VLTextPrefill,
    capture_prefill_states::Bool,
)
    capture_prefill_states && return prefill_result
    return Qwen3VLTextPrefill(
        nothing,
        prefill_result.block_outputs,
        prefill_result.layer_outputs,
        nothing,
        prefill_result.logits,
        prefill_result.rope_layout,
    )
end

_qwen3_vl_generation_decode(text_parameters, token, cache::Qwen3VLKVCache) =
    hf_qwen3_vl_text_decode_step(text_parameters, token, cache)

_qwen3_vl_generation_decode(
    text_parameters,
    token,
    cache::Qwen3VLStaticKVCache,
) = hf_qwen3_vl_text_decode_step_static(text_parameters, token, cache)

"""
    generate_hf_qwen3_vl_tokens(text_parameters, input_ids, rope_layout;
                                vision_features=nothing,
                                max_new_tokens=32, stop_token_ids=nothing,
                                capture_logits=false, cache=:dynamic,
                                static_capacity=nothing,
                                capture_prefill_states=false,
                                strategy=:greedy, temperature=nothing,
                                top_k=nothing, top_p=nothing, min_p=nothing,
                                repetition_penalty=1, presence_penalty=0,
                                frequency_penalty=0, repetition_window=nothing,
                                penalize_prompt=true, top_logprobs=nothing,
                                allowed_token_ids=nothing, allowed_token_sequences=nothing,
                                logit_bias=nothing,
                                rng=Random.default_rng(), sample_uniforms=nothing,
                                capture_distribution=false, on_token=nothing)

Generate one Qwen3-VL sequence from already-tokenized multimodal
prefill inputs. The first output token is selected from the final prefill
logits. Only that selected token is then appended through incremental decode
to obtain the next token, avoiding an extra prompt-token decode and the usual
one-token cache offset bug.

Token ids use LifeAI's one-based convention. The returned cache therefore
contains `prompt_length + generated_count - 1` valid tokens unless generation
stops before a decode is needed. `cache=:static` selects preallocated storage;
`static_capacity` defaults to the exact processed context. The returned static
cache can also be passed as `cache=existing_cache` to start another request
with the same allocations. Its capacity must fit the new request, and
`static_capacity` must be omitted. Prompt validation completes before the
existing cache is reset; a zero-token request also resets it to empty.
The requested length must fit both physical cache positions and mRoPE
coordinates before cache allocation or decoder computation begins.
By default the returned prefill keeps only its last-token logits and layout;
set `capture_prefill_states=true` to retain full prompt input embeddings and
final hidden states for diagnostics.
Generation supports batch size one. The default `strategy=:greedy` is
unchanged. `strategy=:sample` selects host categorical sampling after
temperature, stable top-k, and top-p filtering, with defaults `1`, the full
vocabulary, and `1`. After these filters, `min_p` optionally removes candidates
whose probability is below `min_p` times the highest probability. At `min_p=1`
all tied maxima remain eligible. Zero disables the filter.
Supply an RNG or a `sample_uniforms` sequence with at least
`max_new_tokens` values in `[0, 1)` for replay independent of RNG algorithms.
Each sampled trace records the draw and selected probability;
`capture_distribution=true` also retains the filtered candidates. Sampling
options are validated before vision work or cache reset and require
`strategy=:sample`. A zero-token request consumes no random draws.

Both strategies use the same history as [`generate_hf_text`](@ref). For an ID
appearing `n` times in that history, apply `repetition_penalty` first and
then subtract `presence_penalty + n * frequency_penalty` when `n > 0`.
Both additive penalties accept values in [-2, 2]. Use `repetition_window` and
`penalize_prompt` to limit history. By default it includes all expanded
prompt IDs, including visual placeholders.

Use `allowed_token_ids` to restrict output to a nonempty vector or tuple of
one-based vocabulary IDs. Duplicates have no effect. Use `logit_bias` to
add a value in [-100, 100] per ID after history penalties and before
temperature and filtering, e.g. `logit_bias=Dict(7 => 2.0)`. Both controls
apply to greedy and sampled generation. IDs retain their vocabulary numbering.
To restrict the entire answer, set `allowed_token_sequences` to a nonempty
list of nonempty ID sequences such as `[[2, 7], [2, 9, 4]]` or a reusable
[`HFCandidateSet`](@ref). No candidate may be a proper prefix of another.
A positive budget must fit the longest one.
Stop IDs may only appear at the end. Sequence constraints can be combined
with `logit_bias` and are mutually exclusive with `allowed_token_ids`.
Completing a sequence yields `:sequence` unless EOS or a callback takes priority.

Use `top_logprobs=N` to score the selected ID and the top N alternatives
under the raw model distribution without retaining full logits.

`on_token(token_id)` receives each selected one-based ID synchronously,
including EOS. Return `:stop` to finish with `stop_reason=:callback` and keep
the current token. EOS takes precedence. A thrown exception propagates and
invalidates the logical static prefix. Do not reuse the cache in the callback.
"""
function generate_hf_qwen3_vl_tokens(text_parameters, input_ids, rope_layout::Qwen3VLRopeLayout;
                                     kwargs...)
    return _qwen3_vl_generate_tokens(text_parameters, input_ids, rope_layout, nothing; kwargs...)
end

function _qwen3_vl_generate_tokens(
    text_parameters,
    input_ids,
    rope_layout::Qwen3VLRopeLayout,
    stream,
    sampling=nothing;
    vision_features=nothing,
    max_new_tokens::Integer=32,
    stop_token_ids=nothing,
    capture_logits::Bool=false,
    cache::Union{Symbol,Qwen3VLStaticKVCache}=:dynamic,
    static_capacity=nothing,
    capture_prefill_states::Bool=false,
    strategy::Symbol=:greedy,
    temperature=nothing,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    repetition_penalty=1f0,
    presence_penalty=0f0,
    frequency_penalty=0f0,
    repetition_window=nothing,
    penalize_prompt=true,
    top_logprobs=nothing,
    allowed_token_ids=nothing,
    allowed_token_sequences=nothing,
    logit_bias=nothing,
    rng::AbstractRNG=default_rng(),
    sample_uniforms=nothing,
    capture_distribution::Bool=false,
    allow_video::Bool=false,
    on_token=nothing,
)
    _qwen3_session_callback_preflight(on_token, "on_token")
    preflight = _qwen3_vl_generation_preflight(
        text_parameters,
        stop_token_ids,
        max_new_tokens,
        cache,
        static_capacity,
        :replace,
    )
    requested = preflight.max_new_tokens
    # The chat path captures the controls and draws before vision work.
    if sampling === nothing
        sampling = _qwen3_vl_generation_sampling(
            text_parameters.spec.vocab_size, requested, preflight.stops;
            strategy, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty,
            frequency_penalty, repetition_window, penalize_prompt, top_logprobs,
            allowed_token_ids, allowed_token_sequences, logit_bias, sample_uniforms, capture_distribution,
        )
    end
    tokens = _qwen3_vl_token_matrix(input_ids)
    prompt_length = size(tokens, 1)
    required_capacity = _qwen3_vl_generation_limits(
        text_parameters.spec,
        prompt_length,
        requested,
    )
    _qwen3_vl_generation_existing_capacity(cache, required_capacity)
    prompt_rope_layout = _qwen3_vl_generation_rope_snapshot(rope_layout)
    prompt_contract = _qwen3_vl_generation_prompt_contract(
        text_parameters,
        tokens,
        prompt_rope_layout,
        vision_features,
        requested;
        allow_video,
    )
    stops = preflight.stops
    prompt_ids = vec(copy(tokens))
    generated_ids = Int[]
    trace = NamedTuple[]
    cache_state = _qwen3_vl_generation_cache(
        text_parameters,
        required_capacity,
        cache,
        preflight.static_capacity,
    )
    stop_reason = :length

    if requested == 0
        return (;
            prompt_ids,
            generated_ids,
            token_ids=copy(prompt_ids),
            stop_reason,
            strategy=sampling.strategy,
            trace=Tuple(trace),
            prefill=nothing,
            cache=cache_state,
            cache_mode=preflight.cache_mode,
        )
    end

    prefill_result, cache_state = _qwen3_vl_generation_prefill(
        text_parameters,
        tokens,
        prompt_rope_layout,
        vision_features,
        cache_state,
        capture_prefill_states,
        prompt_contract,
    )
    logits = prefill_result.logits
    host = cpu_device()
    repetition = _hf_repetition_history(sampling.repetition, prompt_ids)
    workspace = sampling.strategy === :sample ? _SamplingWorkspace() : nothing

    for step in 1:requested
        token_policy = _hf_step_policy(sampling.token_policy, sampling.cursor)
        token_id, token_trace = if sampling.strategy === :greedy
            _hf_greedy_choice(logits, host, capture_logits; repetition,
                top_logprobs=sampling.top_logprobs, token_policy)
        else
            _hf_sample_choice(
                logits, host, rng;
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
                min_p=sampling.min_p,
                workspace, repetition, token_policy,
                top_logprobs=sampling.top_logprobs,
                sample_uniform=sampling.uniforms === nothing ? nothing :
                    sampling.uniforms[step],
                capture_logits, capture_distribution,
            )
        end
        push!(generated_ids, token_id)
        push!(trace, merge((; step), token_trace))
        reason = _qwen3_vl_token_stop_reason(token_id, stops, on_token, cache_state,
                                              stream, step == requested, sampling.cursor)
        if reason !== nothing
            stop_reason = reason
            break
        end
        if step < requested
            logits, cache_state = _qwen3_vl_generation_decode(
                text_parameters,
                token_id,
                cache_state,
            )
        end
    end

    return (;
        prompt_ids,
        generated_ids,
        token_ids=vcat(prompt_ids, generated_ids),
        stop_reason,
        strategy=sampling.strategy,
        trace=Tuple(trace),
        prefill=prefill_result,
        cache=cache_state,
        cache_mode=preflight.cache_mode,
    )
end

function _qwen3_vl_generation_media(messages)
    media = Any[]
    for message in messages
        role = _hf_message_value(message, :role; required=true)
        role isa AbstractString || throw(ArgumentError(
            "Qwen3-VL generation chat role must be a string",
        ))
        raw_content = _hf_message_value(message, :content; default=nothing)
        raw_content isa AbstractString && continue
        items = _qwen3_vl_content_list(raw_content, "Qwen3-VL generation")
        for item in items
            content_type = _qwen3_vl_content_value(item, :type; default=nothing)
            has_image = content_type == "image" ||
                _qwen3_vl_content_has(item, :image) ||
                _qwen3_vl_content_has(item, :image_url)
            has_video = content_type == "video" ||
                _qwen3_vl_content_has(item, :video) ||
                _qwen3_vl_content_has(item, :video_url)
            has_image && has_video && throw(ArgumentError("a media item must be either image or video"))
            if has_image
                String(role) == "user" || throw(ArgumentError(
                    "Qwen3-VL generation only accepts image content in user messages",
                ))
                _qwen3_vl_content_has(item, :image_url) && throw(ArgumentError(
                    "Qwen3-VL image_url loading is not implemented; pass an image path " *
                    "or UInt8 array in the image field",
                ))
                _qwen3_vl_content_has(item, :image) || throw(ArgumentError(
                    "Qwen3-VL image content requires an image payload",
                ))
                image = _qwen3_vl_content_value(item, :image; default=nothing)
                image === nothing && throw(ArgumentError(
                    "Qwen3-VL image payload must not be null",
                ))
                push!(media, (; kind=:image, payload=image))
            elseif has_video
                String(role) == "user" || throw(ArgumentError(
                    "Qwen3-VL generation only accepts video content in user messages",
                ))
                _qwen3_vl_content_has(item, :video_url) && throw(ArgumentError(
                    "Qwen3-VL video_url loading is not implemented; pass a frame sequence " *
                    "or 4D UInt8 tensor in the video field",
                ))
                _qwen3_vl_content_has(item, :video) || throw(ArgumentError(
                    "Qwen3-VL video content requires a video payload",
                ))
                video = _qwen3_vl_content_value(item, :video; default=nothing)
                video === nothing && throw(ArgumentError(
                    "Qwen3-VL video payload must not be null",
                ))
                if video isa Qwen3VLPreparedMedia
                    for key in (:fps, :frame_indices, :target_fps, :min_frames, :max_frames, :frame_sampling)
                        _qwen3_vl_content_has(item, key) && throw(ArgumentError(
                            "set $key when preparing the video, not during reuse"))
                    end
                end
                fps = _qwen3_vl_content_value(item, :fps; default=24.0)
                frame_indices = _qwen3_vl_content_value(item, :frame_indices; default=nothing)
                target_fps = _qwen3_vl_content_value(item, :target_fps; default=2.0)
                min_frames = _qwen3_vl_content_value(item, :min_frames; default=4)
                max_frames = _qwen3_vl_content_value(item, :max_frames; default=32)
                frame_sampling = _qwen3_vl_frame_sampling(
                    _qwen3_vl_content_value(item, :frame_sampling; default=:uniform))
                push!(media, (; kind=:video, payload=video, fps, frame_indices, target_fps, min_frames, max_frames, frame_sampling))
            end
        end
    end
    isempty(media) && throw(ArgumentError(
        "Qwen3-VL raw generation requires at least one image or video",
    ))
    return media
end

function _qwen3_vl_generation_process_image(image, processor_spec)
    if image isa AbstractString
        return qwen3_vl_process_image(image; spec=processor_spec)
    elseif image isa AbstractArray{UInt8,3}
        layout = if size(image, 3) == 3
            :hwc
        elseif size(image, 1) == 3
            :chw
        else
            throw(DimensionMismatch(
                "Qwen3-VL UInt8 image arrays must have three RGB channels",
            ))
        end
        return qwen3_vl_process_image(image; layout, spec=processor_spec)
    end
    throw(ArgumentError(
        "Qwen3-VL image payload must be a local path or a three-dimensional " *
        "UInt8 array",
    ))
end

function _qwen3_vl_generation_images(messages)
    media = _qwen3_vl_generation_media(messages)
    any(entry -> entry.kind !== :image, media) && throw(ArgumentError(
        "Qwen3-VL image-only helper received non-image media",
    ))
    return Any[entry.payload for entry in media]
end

function _qwen3_vl_generation_process_images(images, processor_spec)
    isempty(images) && throw(ArgumentError(
        "Qwen3-VL raw generation requires at least one image",
    ))
    processed = map(image -> _qwen3_vl_generation_process_image(image, processor_spec), images)
    return (;
        pixel_values=reduce(hcat, [item.pixel_values for item in processed]),
        grid_thw=reduce(hcat, [item.grid_thw for item in processed]),
        original_sizes=[item.original_size for item in processed],
        resized_sizes=[item.resized_size for item in processed],
    )
end

# Avoid copying a single raw input and allow fully prepared chats to carry
# no pixel matrix. Metadata still covers every item in prompt order.
function _qwen3_vl_media_pixels(blocks)
    isempty(blocks) && return nothing
    length(blocks) == 1 && return only(blocks)
    return reduce(hcat, blocks)
end

function _qwen3_vl_generation_process_media(
    media,
    processor_spec::Qwen3VLProcessorSpec,
    video_processor_spec::Qwen3VLProcessorSpec;
    vision_parameters=nothing,
)
    isempty(media) && throw(ArgumentError(
        "Qwen3-VL raw generation requires at least one image or video",
    ))
    pixel_blocks = Matrix{Float32}[]
    combined_grids = Matrix{Int}[]
    image_grids = Matrix{Int}[]
    video_grids = Matrix{Int}[]
    original_image_sizes = Tuple{Int,Int}[]
    resized_image_sizes = Tuple{Int,Int}[]
    original_video_sizes = Tuple{Int,Int}[]
    resized_video_sizes = Tuple{Int,Int}[]
    video_timestamps = Vector{Float64}[]

    prepared = Union{Nothing,Qwen3VLPreparedMedia}[]
    for entry in media
        image = entry.kind === :image
        spec = image ? processor_spec : video_processor_spec
        if entry.payload isa Qwen3VLPreparedMedia
            item = entry.payload
            item.kind === entry.kind || throw(ArgumentError("prepared media kind mismatch"))
            item.vision === vision_parameters ||
                throw(ArgumentError("prepared media belongs to different vision parameters"))
            item.processor === spec ||
                throw(ArgumentError("prepared media processor settings have changed"))
            grid = reshape(collect(item.grid), 3, 1)
            push!(prepared, item)
            image || push!(video_timestamps, collect(Float64, item.timestamps))
        else
            item = _qwen3_vl_process_media_item(entry, spec)
            grid = item.grid_thw
            push!(prepared, nothing)
            push!(pixel_blocks, item.pixel_values)
            image || push!(video_timestamps, item.timestamps)
        end
        push!(combined_grids, grid)
        push!(image ? image_grids : video_grids, grid)
        push!(image ? original_image_sizes : original_video_sizes, item.original_size)
        push!(image ? resized_image_sizes : resized_video_sizes, item.resized_size)
    end

    return (;
        prepared,
        pixel_values=_qwen3_vl_media_pixels(pixel_blocks),
        grid_thw=reduce(hcat, combined_grids),
        image_grid_thw=isempty(image_grids) ? nothing : reduce(hcat, image_grids),
        video_grid_thw=isempty(video_grids) ? nothing : reduce(hcat, video_grids),
        original_image_sizes,
        resized_image_sizes,
        original_video_sizes,
        resized_video_sizes,
        video_timestamps,
    )
end

function _qwen3_vl_generation_visual_token_preflight(
    text_parameters,
    grid_thw,
    processor_spec::Qwen3VLProcessorSpec,
    max_new_tokens::Int,
    prompt_ids::AbstractVector{<:Integer},
)
    size(grid_thw, 1) == 3 && size(grid_thw, 2) > 0 || throw(DimensionMismatch(
        "Qwen3-VL media grids must have shape (3, media_count) with at least one item",
    ))
    visual_tokens = sum(big(qwen3_vl_video_token_count(
        Tuple(grid_thw[:, media]); spec=processor_spec,
    )) for media in axes(grid_thw, 2))
    limit = text_parameters.spec.max_position_embeddings
    visual_tokens <= limit ||
        throw(ArgumentError(
            "Qwen3-VL visual merge token count exceeds max_position_embeddings",
        ))
    visual_tokens <= length(prompt_ids) || throw(ArgumentError(
        "Qwen3-VL visual tokens exceed the expanded prompt length",
    ))
    _qwen3_vl_generation_limits(text_parameters.spec, length(prompt_ids), max_new_tokens)
    return nothing
end

function _qwen3_vl_generation_vision_features(
    vision_parameters,
    processed,
    max_new_tokens::Int,
)
    max_new_tokens == 0 && return nothing
    vision_dtype = eltype(vision_parameters.patch_weight)
    to_device = _bf16a_device_mover(vision_parameters.patch_weight)
    pixels = to_device(vision_dtype.(processed.pixel_values))
    vision_input = Qwen3VLVisionInput(
        pixels,
        processed.grid_thw;
        spec=vision_parameters.spec,
    )
    return hf_qwen3_vl_vision_forward(
        vision_parameters,
        vision_input,
    )
end

# Only merged visual tokens enter the language model. Avoid converting the
# larger per-patch output or retaining it in the generation cache.
function _qwen3_vl_chat_features(vision, processed, requested, text)
    requested == 0 && return nothing
    features = _qwen3_vl_reuse_media(vision, processed, requested, eltype(text.embedding))
    features === nothing && return nothing
    eltype(features.visual_embeddings) === eltype(text.embedding) && return features
    # The only mixed combination admitted by _qwen3_vl_check_generation_model
    # is Float32 vision with a BF16 decoder on the same device.
    return (; visual_embeddings=BFloat16.(features.visual_embeddings),
            deepstack=map(feature -> BFloat16.(feature), features.deepstack))
end

function _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer;
                                          allow_fp32_vision::Bool=false)
    tokenizer.profile === :qwen3_vl_generation || throw(ArgumentError(
        "generate_hf_qwen3_vl requires a Qwen3-VL tokenizer",
    ))
    vision_parameters.spec.out_hidden_size == text_parameters.spec.hidden_size ||
        throw(DimensionMismatch(
            "Qwen3-VL vision output width does not match text hidden size",
        ))
    vision_dtype = eltype(vision_parameters.patch_weight)
    text_dtype = eltype(text_parameters.embedding)
    mixed = allow_fp32_vision && vision_dtype === Float32 && text_dtype === BFloat16
    (vision_dtype === text_dtype || mixed) || throw(ArgumentError(
        "Qwen3-VL vision and text parameter dtypes must match unless Float32 vision " *
        "and BF16 text are explicitly enabled with allow_fp32_vision=true",
    ))
    get_device(vision_parameters.patch_weight) ==
        get_device(text_parameters.embedding) || throw(ArgumentError(
            "Qwen3-VL vision and text parameters must reside on the same device",
        ))
    return nothing
end

function _qwen3_vl_prepare_chat(
    text_parameters, tokenizer, messages, requested;
    processor_spec, video_processor_spec, tools, add_vision_id,
    cache=:dynamic, static_capacity=nothing, vision_parameters=nothing,
)
    message_list = collect(Any, messages)
    media = _qwen3_vl_generation_media(message_list)
    processed = _qwen3_vl_generation_process_media(
        media,
        processor_spec,
        video_processor_spec; vision_parameters,
    )
    has_videos = processed.video_grid_thw !== nothing
    prompt = apply_qwen3_vl_chat_template(
        tokenizer,
        message_list;
        tools,
        add_generation_prompt=true,
        add_vision_id,
    )
    expanded_prompt = prompt
    if processed.image_grid_thw !== nothing
        expanded_prompt = qwen3_vl_expand_image_placeholders(
            expanded_prompt,
            processed.image_grid_thw;
            spec=processor_spec,
        )
    end
    if has_videos
        expanded_prompt = qwen3_vl_expand_video_placeholders(
            expanded_prompt,
            processed.video_grid_thw,
            processed.video_timestamps;
            spec=video_processor_spec,
        )
    end
    prompt_ids = encode(tokenizer, expanded_prompt; add_special_tokens=false)
    required_capacity = _qwen3_vl_generation_prompt_preflight(
        text_parameters,
        prompt_ids,
        requested,
        static_capacity,
    )
    _qwen3_vl_generation_existing_capacity(cache, required_capacity)
    rope_layout = qwen3_vl_rope_layout(
        prompt_ids,
        processed.image_grid_thw;
        video_grid_thw=processed.video_grid_thw,
        checkpoint=text_parameters.checkpoint,
    )
    _qwen3_vl_generation_mrope_horizon_preflight(
        text_parameters,
        _qwen3_vl_token_matrix(prompt_ids),
        rope_layout,
        requested,
    )
    _qwen3_vl_generation_visual_token_preflight(
        text_parameters,
        processed.grid_thw,
        processor_spec,
        requested,
        prompt_ids,
    )
    return (; prompt, expanded_prompt, prompt_ids, processed, rope_layout, has_videos)
end

function _qwen3_vl_finish_chat(tokenizer, request, generated, decode_errors, skip_special_tokens,
                              stream, column=1)
    (; prompt, expanded_prompt, processed, rope_layout) = request
    (; completion, text) = _qwen3_decoded_text(tokenizer, generated.prompt_ids,
        generated.generated_ids, generated.token_ids, stream, column;
        errors=decode_errors, skip_special_tokens)
    image_count = length(processed.original_image_sizes)
    return merge(generated, (;
        prompt,
        expanded_prompt,
        completion,
        text,
        image_grid_thw=processed.image_grid_thw === nothing ? nothing : copy(processed.image_grid_thw),
        video_grid_thw=processed.video_grid_thw === nothing ? nothing : copy(processed.video_grid_thw),
        original_image_sizes=processed.original_image_sizes,
        resized_image_sizes=processed.resized_image_sizes,
        original_image_size=image_count == 1 ? only(processed.original_image_sizes) : nothing,
        resized_image_size=image_count == 1 ? only(processed.resized_image_sizes) : nothing,
        original_video_sizes=processed.original_video_sizes,
        resized_video_sizes=processed.resized_video_sizes,
        video_timestamps=processed.video_timestamps,
        rope_layout,
    ))
end

"""
    generate_hf_qwen3_vl(vision_parameters, text_parameters, tokenizer,
                         messages; max_new_tokens=32, ...)

Run the raw image/video Qwen3-VL chat path: exact image/video processing,
content-list rendering, per-grid placeholder and timestamp expansion, tokenizer
encoding, mRoPE layout, vision tower, cached multimodal prefill, and
incremental decode. Image content must carry a local path or 3D UInt8 array in
`image`; video content must carry a frame sequence (paths or 3D UInt8 frames),
a 4D UInt8 tensor (with optional `fps` and `frame_indices`), a decoded video,
or a local container path in `video`. To reuse merged vision features across
questions, supply a [`Qwen3VLPreparedMedia`](@ref) in the matching field.
Pass `on_token(token_id)` for streaming IDs. Return `:stop` to finish after
that token, as in [`generate_hf_qwen3_vl_tokens`](@ref).
`on_text(piece)` receives nonempty UTF-8 strings after `on_token`. Their
concatenation equals `completion`, including the effects of `decode_errors`
and `skip_special_tokens`. Either callback can return `:stop` after the
current token. A truncated final character follows `decode_errors`.
`stop_strings` accepts a literal string or list of strings. Matches in the
completion stop generation with `:stop_string` and are excluded from visible
text, as in [`generate_hf_text`](@ref). Prompt text is never matched.
To discourage repeated output without penalizing prompt IDs, use e.g.
`repetition_penalty=1.1, penalize_prompt=false`. Set `presence_penalty` to
subtract a fixed amount per seen ID or `frequency_penalty` to subtract an
amount per occurrence. Set `repetition_window` to count only the most recent
IDs. Set `allowed_token_ids` and `logit_bias` to restrict or favor output IDs.
To choose among complete answers, use `allowed_token_sequences` as in
[`generate_hf_qwen3_vl_tokens`](@ref). EOS, stop strings and callbacks take
precedence over `:sequence`.
Use `top_logprobs` for per-token model log probabilities over the original
vocabulary as in [`generate_hf_text`](@ref). For sampling, set
`min_p` to a fraction of the most likely token's probability as in
[`generate_hf_qwen3_vl_tokens`](@ref).

Pass `allow_fp32_vision=true` to use a Float32 vision tower with a BF16
decoder. The main and DeepStack features are cast after visual merging.
The model weights must already be loaded with the desired dtypes.
"""
function generate_hf_qwen3_vl(
    vision_parameters,
    text_parameters,
    tokenizer::HFQwen3Tokenizer,
    messages;
    max_new_tokens::Integer=32,
    stop_token_ids=nothing,
    stop_strings=nothing,
    tools=nothing,
    add_vision_id::Bool=false,
    allow_fp32_vision::Bool=false,
    capture_logits::Bool=false,
    decode_errors::Symbol=:replace,
    skip_special_tokens::Bool=true,
    processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
    cache::Union{Symbol,Qwen3VLStaticKVCache}=:dynamic,
    static_capacity=nothing,
    capture_prefill_states::Bool=false,
    strategy::Symbol=:greedy,
    temperature=nothing,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    repetition_penalty=1f0,
    presence_penalty=0f0,
    frequency_penalty=0f0,
    repetition_window=nothing,
    penalize_prompt=true,
    top_logprobs=nothing,
    allowed_token_ids=nothing,
    allowed_token_sequences=nothing,
    logit_bias=nothing,
    rng::AbstractRNG=default_rng(),
    sample_uniforms=nothing,
    capture_distribution::Bool=false,
    on_token=nothing,
    on_text=nothing,
)
    _qwen3_session_callback_preflight(on_token, "on_token")
    stream = _qwen3_text_stream(tokenizer, on_text; stop_strings, errors=decode_errors, skip_special_tokens)
    _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer; allow_fp32_vision)
    resolved_stops = stop_token_ids === nothing ?
        tokenizer.eos_ids : stop_token_ids
    preflight = _qwen3_vl_generation_preflight(
        text_parameters,
        resolved_stops,
        max_new_tokens,
        cache,
        static_capacity,
        decode_errors,
    )
    requested = preflight.max_new_tokens
    sampling = _qwen3_vl_generation_sampling(
        text_parameters.spec.vocab_size, requested, preflight.stops;
        strategy, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty,
        frequency_penalty, repetition_window, penalize_prompt, top_logprobs,
        allowed_token_ids, allowed_token_sequences, logit_bias, sample_uniforms, capture_distribution,
    )

    request = _qwen3_vl_prepare_chat(
        text_parameters, tokenizer, messages, requested;
        processor_spec, video_processor_spec, tools, add_vision_id,
        cache, static_capacity=preflight.static_capacity, vision_parameters,
    )
    (; prompt_ids, rope_layout, processed, has_videos) = request
    vision_features = _qwen3_vl_chat_features(
        vision_parameters, processed, requested, text_parameters,
    )
    generated = _qwen3_vl_generate_tokens(
        text_parameters,
        prompt_ids,
        rope_layout,
        stream,
        sampling;
        vision_features,
        max_new_tokens=requested,
        stop_token_ids=preflight.stops,
        capture_logits,
        cache,
        static_capacity=preflight.static_capacity,
        capture_prefill_states,
        rng,
        capture_distribution,
        allow_video=has_videos,
        on_token,
    )
    return _qwen3_vl_finish_chat(tokenizer, request, generated, decode_errors, skip_special_tokens, stream)
end

function _qwen3_vl_batch_chat_features(vision, text, prompts, options)
    options.requested == 0 && return nothing
    media = [p.processed for (p, budget) in zip(prompts, options.budgets) if budget > 0]
    pixels = [m.pixel_values for m in media if m.pixel_values !== nothing]
    combined = (;
        pixel_values=_qwen3_vl_media_pixels(pixels),
        grid_thw=reduce(hcat, [m.grid_thw for m in media]),
        prepared=reduce(vcat, [m.prepared for m in media]),
    )
    features = _qwen3_vl_chat_features(vision, combined, options.requested, text)
    # The decoder needs only merged tokens. Drop the larger per-patch output.
    return (; features.visual_embeddings, features.deepstack)
end

"""
    generate_hf_qwen3_vl_batch(vision_parameters, text_parameters, tokenizer,
                               conversations; max_new_tokens=32, max_prefill_tokens=2048, ...)

Greedy or sampled Qwen3-VL generation for a vector of independent image/video chats. Each
element is a message list accepted by `generate_hf_qwen3_vl`. Pass an integer
`max_new_tokens` or one nonnegative budget per conversation, e.g. `[8, 0, 32]`.
Zero-budget chats keep their input metadata and skip the vision tower. Process
all remaining raw media in one vision pass, reusing any prepared items. Left-pad to the longest expanded prompt
and use a dynamic or static batch cache. The per-prompt prefill limit applies to the
padded width. Attention storage also scales with the number of conversations.

The returned `results` are in input order, with unpadded prompt IDs, completions
and individual stop reasons. `attention_mask` has shape (prompt width, batch).
All token IDs, including the masked filler `pad_token_id`, are one-based.
The shared `stop_token_ids` default to the tokenizer's EOS IDs. To override
individual chats, pass `stop_token_ids_by_request` in input order. For example,
`[nothing, Int[], [2]]` inherits the shared IDs for the first chat, disables
early stopping for the second and stops the third on token 2 only.
Pass `cache=:static` or a reusable `Qwen3VLBatchStaticKVCache` for bounded K/V
storage. Use `strategy=:sample` with optional temperature, top-k, top-p and min-p.
To mix strategies or filters, pass `sampling_by_request` in chat order, e.g.
`[nothing, (; strategy=:sample, temperature=0.8, top_k=32, min_p=0.05)]`.
Each chat has its own repetition history. Override `repetition_penalty`,
`presence_penalty`, `frequency_penalty`, `repetition_window` or `penalize_prompt`
via the same named tuples, including on greedy columns. Batch padding
is excluded. Override `allowed_token_sequences`, `allowed_token_ids` and
`logit_bias` independently per chat. Explicitly set an inherited restriction to
`nothing` when switching between single IDs and complete sequences.
Set `top_logprobs` globally or per chat. An explicit
`(; top_logprobs=nothing)` disables scoring for that chat.
As for a single chat, `allow_fp32_vision=true` permits a Float32 vision tower
and BF16 text decoder, with conversion only after visual merging.
Pass `on_token(column, token_id)` for streaming IDs and `on_text(column, piece)`
for complete UTF-8 text. Each column buffers partial characters independently.
Set `stop_strings` for all chats and optionally `stop_strings_by_request` in
chat order. Each entry accepts a string or list, `nothing` to inherit the
shared delimiters, or an empty list to disable matching for that column.
Returning `:stop` from either callback ends only that chat. For reproducible
draws, pass `sample_uniforms[step, column]` as described in
[`generate_hf_qwen3_vl_batch_tokens`](@ref).
"""
function generate_hf_qwen3_vl_batch(
    vision_parameters, text_parameters, tokenizer::HFQwen3Tokenizer,
    conversations::AbstractVector;
    max_new_tokens=32,
    max_prefill_tokens::Integer=2048,
    pad_token_id::Integer=1,
    stop_token_ids=nothing,
    stop_token_ids_by_request=nothing,
    stop_strings=nothing,
    stop_strings_by_request=nothing,
    sampling_by_request=nothing,
    on_token=nothing,
    on_text=nothing,
    cache=:dynamic,
    static_capacity=nothing,
    strategy::Symbol=:greedy,
    temperature=nothing,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    repetition_penalty=1f0,
    presence_penalty=0f0,
    frequency_penalty=0f0,
    repetition_window=nothing,
    penalize_prompt=true,
    top_logprobs=nothing,
    allowed_token_ids=nothing,
    allowed_token_sequences=nothing,
    logit_bias=nothing,
    rng::AbstractRNG=default_rng(),
    sample_uniforms=nothing,
    capture_distribution::Bool=false,
    tools=nothing,
    add_vision_id::Bool=false,
    allow_fp32_vision::Bool=false,
    capture_logits::Bool=false,
    decode_errors::Symbol=:replace,
    skip_special_tokens::Bool=true,
    processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    isempty(conversations) && throw(ArgumentError("Qwen3-VL requires at least one chat"))
    Base.require_one_based_indexing(conversations)
    _qwen3_vl_check_generation_model(vision_parameters, text_parameters, tokenizer; allow_fp32_vision)
    decode_errors in (:strict, :replace) || throw(ArgumentError(
        "decode_errors must be :strict or :replace"))
    stream = _qwen3_text_stream(tokenizer, on_text; batch_size=length(conversations),
                                stop_strings, stop_strings_by_request, errors=decode_errors,
                                skip_special_tokens)
    options = _qwen3_vl_batch_options(text_parameters, length(conversations),
        max_new_tokens, max_prefill_tokens, pad_token_id,
        stop_token_ids === nothing ? tokenizer.eos_ids : stop_token_ids,
        cache, static_capacity, strategy, temperature, top_k, top_p, sample_uniforms,
        capture_distribution; min_p, stop_token_ids_by_request, sampling_by_request, on_token,
        repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
        penalize_prompt, top_logprobs, allowed_token_ids, allowed_token_sequences, logit_bias)
    (; budgets, limit) = options
    prompts = map(conversations, budgets) do messages, budget
        item = _qwen3_vl_prepare_chat(
            text_parameters, tokenizer, messages, budget;
            processor_spec, video_processor_spec, tools, add_vision_id,
            static_capacity=options.capacity, vision_parameters,
        )
        length(item.prompt_ids) <= limit || throw(ArgumentError("batch prefill exceeds max_prefill_tokens"))
        item
    end
    # The longest prompt and the largest budget can belong to different chats.
    # Check the physical padded horizon before touching the vision tower.
    width = maximum(p -> length(p.prompt_ids), prompts)
    _qwen3_vl_batch_context(text_parameters.spec, width, options)

    # Input grids, merged patches and DeepStack features all follow chat order.
    # Use views for per-chat validation, then scatter the merged output directly.
    features = _qwen3_vl_batch_chat_features(vision_parameters, text_parameters, prompts, options)
    counts = map(prompts, budgets) do p, budget
        budget > 0 ? count(p.rope_layout.visual_mask) : 0
    end
    if features !== nothing
        length(features.deepstack) == 3 || throw(DimensionMismatch(
            "Qwen3-VL generation prefill requires exactly three DeepStack features"))
        _validate_qwen3_vl_text_feature_geometry(text_parameters, features, sum(counts))
    end
    offset = 0
    requests = map(prompts, counts) do p, n
        vision_features = if n > 0
            cols = (offset + 1):(offset + n)
            offset += n
            (; visual_embeddings=view(features.visual_embeddings, :, cols),
                deepstack=map(f -> view(f, :, cols), features.deepstack))
        end
        (; input_ids=p.prompt_ids, p.rope_layout, vision_features, allow_video=p.has_videos)
    end
    batch = _qwen3_vl_run_batch(text_parameters, requests, options, rng, capture_logits;
                                 merged_features=features, stream)
    results = map(eachindex(prompts)) do b
        _qwen3_vl_finish_chat(tokenizer, prompts[b], batch.results[b], decode_errors,
                              skip_special_tokens, stream, b)
    end
    return merge(batch, (; results))
end
