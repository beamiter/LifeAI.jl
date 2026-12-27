using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, default_rng, rand

function _hf_generation_last_logits(logits, host)
    ndims(logits) == 3 || throw(DimensionMismatch(
        "generation logits must have shape (vocab, sequence, batch)",
    ))
    size(logits, 2) > 0 || throw(DimensionMismatch(
        "generation logits must contain at least one sequence position",
    ))
    size(logits, 3) == 1 || throw(DimensionMismatch(
        "generation currently requires batch size one",
    ))
    values = vec(host(@view(logits[:, end, 1])))
    _sampling_length(values, "logits")
    return values
end

# The caller guarantees nonempty, finite host logits. Rank in the input
# precision with the same signed-zero ordering and stable ties as sortperm.
_hf_top_two(values) = _hf_top_two(values, getindex)
_hf_top_two(values::StridedVector{BFloat16}) =
    _hf_top_two(reinterpret(UInt16, values), _hf_bf16_order)

# For finite BF16 values, invert every bit of a negative value and flip
# just the sign of a nonnegative one. The unsigned keys order subnormals
# and -0 < +0 correctly without widening the full vocabulary.
@inline function _hf_bf16_order(bits, i)
    x = @inbounds bits[i]
    return x ⊻ ifelse(x >= 0x8000, 0xffff, 0x8000)
end

function _hf_top_two(values, read_at)
    best = firstindex(values)
    length(values) == 1 && return best, best
    runner_up = best + 1
    if isless(read_at(values, best), read_at(values, runner_up))
        best, runner_up = runner_up, best
    end
    @inbounds for i in (firstindex(values) + 2):lastindex(values)
        isless(read_at(values, runner_up), read_at(values, i)) || continue
        if isless(read_at(values, best), read_at(values, i))
            best, runner_up = i, best
        else
            runner_up = i
        end
    end
    return best, runner_up
end

function _hf_logprob_count(value, vocab_size)
    value === nothing && return nothing
    count = _strict_host_int(value, "top_logprobs")
    0 <= count <= vocab_size || throw(ArgumentError(
        "top_logprobs must be between 0 and the vocabulary size ($vocab_size)"))
    return count
end

_hf_logprob_trace(trace, raw, ::Nothing) = trace

function _hf_logprob_trace(trace, raw, count::Int)
    # Score the original model distribution, even if the chosen token was
    # promoted by a penalty or removed from the raw top N by a tie.
    0 <= count <= length(raw) || throw(ArgumentError("top_logprobs exceeds the logits length"))
    ctx = _hf_logprob_context(raw)
    ids = count == 0 ? (1:0) : _stable_topk_order(ctx.values, count)
    top_logprobs = [(; token_id=i, hf_token_id=i - 1, logprob=_hf_token_logprob(ctx, i)) for i in ids]
    return merge(trace, (; model_logprob=_hf_token_logprob(ctx, trace.token_id), top_logprobs))
end

function _hf_greedy_choice(logits, host, capture_logits::Bool;
                           repetition=nothing, token_policy=nothing, top_logprobs=nothing)
    raw = _hf_generation_last_logits(logits, host)
    values, vocab_ids = _hf_choice_scores(raw, repetition, token_policy)
    _hf_validate_choice_scores(values)
    top, second = _hf_top_two(values)
    token_id = _hf_vocab_id(vocab_ids, top)
    second_id = _hf_vocab_id(vocab_ids, second)
    top_logit = Float32(_hf_score_at(values, top))
    second_logit = Float32(_hf_score_at(values, second))
    trace = (;
        token_id,
        hf_token_id=token_id - 1,
        top_logit,
        second_token_id=second_id,
        second_hf_token_id=second_id - 1,
        second_logit,
        margin=top_logit - second_logit,
        logits=capture_logits ? _sampling_float32(raw) : nothing,
    )
    return _hf_record_choice!(repetition, token_id, _hf_logprob_trace(trace, raw, top_logprobs))
end

function _hf_sampling_options(temperature, top_k, top_p; min_p=nothing)
    temperature isa Real && !(temperature isa Bool) || throw(ArgumentError(
        "temperature must be a real number other than Bool",
    ))
    isfinite(temperature) && temperature > 0 || throw(ArgumentError(
        "temperature must be finite and positive",
    ))
    resolved_temperature = Float32(temperature)
    isfinite(resolved_temperature) && resolved_temperature > 0 ||
        throw(ArgumentError(
            "temperature must remain finite and positive at Float32 " *
            "sampling precision",
        ))

    resolved_top_k = _strict_host_int(top_k, "top_k")
    resolved_top_k > 0 || throw(ArgumentError("top_k must be positive"))

    top_p isa Real && !(top_p isa Bool) || throw(ArgumentError(
        "top_p must be a real number other than Bool",
    ))
    isfinite(top_p) && 0 < top_p <= 1 || throw(ArgumentError(
        "top_p must be finite and in (0, 1]",
    ))
    resolved_top_p = Float32(top_p)
    isfinite(resolved_top_p) && resolved_top_p > 0 || throw(ArgumentError(
        "top_p must remain finite and positive at Float32 sampling precision",
    ))
    return (;
        temperature=resolved_temperature,
        top_k=resolved_top_k,
        top_p=resolved_top_p,
        min_p=_sampling_min_p(min_p),
    )
end

function _hf_sample_choice(
    logits,
    host,
    rng::AbstractRNG;
    temperature::Real,
    top_k,
    top_p,
    min_p=nothing,
    workspace=nothing,
    repetition=nothing,
    token_policy=nothing,
    top_logprobs=nothing,
    sample_uniform=nothing,
    capture_logits::Bool=false,
    capture_distribution::Bool=false,
)
    raw = _hf_generation_last_logits(logits, host)
    values, vocab_ids = _hf_choice_scores(raw, repetition, token_policy)
    options = _sampling_options(temperature, top_k, top_p, min_p)
    prepared = _sampling_prepare(values, options, workspace)
    filtered_logits, probabilities = prepared.scores, prepared.probabilities
    # Preserve an explicit draw's type until the sampler validates it
    # and compares it at host precision. In particular, pre-converting here
    # would turn `Bool` into an accepted 0/1 value and could move a Float64 CDF
    # boundary before the sampler sees it.
    uniform = sample_uniform === nothing ? rand(rng, Float32) : sample_uniform
    selected = _sample_prepared(prepared, uniform)
    token_id = _hf_vocab_id(vocab_ids, selected)
    top, second = _hf_top_two(values)
    second_id = _hf_vocab_id(vocab_ids, second)
    # Most decode steps only need the count. Materialize the candidate list
    # exclusively for a requested trace, keeping fallback Float64 precision.
    distribution = if capture_distribution
        kept = findall(isfinite, filtered_logits)
        ids = _hf_vocab_id(vocab_ids, kept)
        (;
            token_ids=ids,
            hf_token_ids=ids .- 1,
            logits=filtered_logits[kept],
            probabilities=probabilities[kept],
        )
    else
        nothing
    end
    candidate_count = isnothing(distribution) ?
        count(i -> isfinite(filtered_logits[i]), prepared.ids) : length(distribution.token_ids)
    best_score = _hf_score_at(values, top)
    runner_up = _hf_score_at(values, second)
    trace = (;
        token_id,
        hf_token_id=token_id - 1,
        top_logit=Float32(best_score),
        second_token_id=second_id,
        second_hf_token_id=second_id - 1,
        second_logit=Float32(runner_up),
        margin=Float32(best_score - runner_up),
        logits=capture_logits ? _sampling_float32(raw) : nothing,
        sample_uniform=uniform,
        sampled_probability=probabilities[selected],
        candidate_count,
        temperature=Float32(temperature),
        top_k=Int(top_k),
        top_p=Float32(top_p),
        distribution,
    )
    if min_p !== nothing
        trace = merge(trace, (; min_p=Float32(min_p)))
    end
    return _hf_record_choice!(repetition, token_id, _hf_logprob_trace(trace, raw, top_logprobs))
end

function _hf_generation_limits(model::GPTModel, prompt_length::Int, max_new_tokens::Int)
    max_new_tokens >= 0 || throw(ArgumentError("max_new_tokens must be non-negative"))
    prompt_length > 0 || throw(ArgumentError("prompt must encode to at least one token"))
    processed = try
        Base.Checked.checked_add(
            prompt_length,
            max(0, max_new_tokens - 1),
        )
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "prompt plus generated context exceeds the host integer range",
        ))
    end
    processed <= model.max_seq_len || throw(ArgumentError(
        "prompt plus generated context exceeds model.max_seq_len",
    ))
    return nothing
end

"""
    generate_hf_text(bundle, prompt; cache=:dynamic, max_new_tokens=32, ...)

Generate from a bundle returned by `load_hf_qwen3_bundle` or
`load_hf_gpt2_bundle`. `strategy=:config`
uses the validated official sampling settings; `sample_uniforms` can freeze the
categorical draws independently of the Julia/PyTorch RNG implementation. The
result contains prompt/new/all token ids, decoded text, stop reason, and a
per-step trace. Use `on_token(id)` to observe each selected ID and
`on_text(piece)` to receive nonempty UTF-8 fragments of the completion.
Only `on_text` can return `:stop` to stop after the current token. Pass
`stop_strings` as a nonempty literal or a list of literals to stop at a match
in the completion. The delimiter and any remaining text in its last token
are hidden from text output. IDs and trace include that token. EOS wins
over `:stop_string`, which takes precedence over `:callback`.

Dynamic and static caches keep all prompt keys and values, projecting only
the last prompt position to vocabulary logits. As with cached decoding,
changing the matrix shape can cause small floating-point differences
compared to `cache=:full`.

`repetition_penalty` (default 1) adjusts each distinct prior token once,
before greedy selection or temperature and top-k/top-p sampling. Negative
scores are multiplied by the penalty, other scores divided by it. Set
`penalize_prompt=false` to count generated IDs only. `repetition_window=N`
limits history to the last N IDs (default all). Captured logits remain raw.
For each token appearing `count` times in this same history, subtract
`presence_penalty + frequency_penalty * count` after the multiplicative
adjustment. Both options default to zero and accept values in [-2, 2].
Negative values encourage reuse. Ranks, margins and sampling probabilities
use adjusted scores.

For sampling, `min_p` in [0, 1] keeps candidates with probability at least
`min_p` times the largest probability after temperature, top-k and top-p.
Zero disables filtering, one keeps all remaining maxima. Supplying a value
adds `min_p` to the trace. The default `nothing` leaves the trace unchanged.

Use `allowed_token_ids` to restrict every step to a nonempty vector or tuple
of one-based token IDs. Duplicates count once. Include EOS explicitly to
allow EOS stopping. `logit_bias` maps one-based IDs to adjustments in
[-100, 100], added after history penalties and before temperature. Both
options apply to greedy and sampled generation. A bias cannot reintroduce
an excluded ID. Sampling normalizes over retained candidates and draws in
vocabulary order. Raw logits and model log probabilities continue to refer
to the full vocabulary.

Use `allowed_token_sequences=[[a, b], [a, c, d]]` instead of `allowed_token_ids`
to select an entire label. At each step the model chooses only among valid
next IDs after the generated prefix. Finishing a label returns `:sequence`.
EOS, stop strings and callbacks retain priority and may interrupt a label.
Duplicate paths count once. No label may be a proper prefix of another,
and stop IDs are only allowed at the end. A positive token budget must fit
the longest label. Bias and sampling filters still apply at each branch.

For repeated requests, pass `allowed_token_sequences=plan` with a plan from
[`prepare_hf_candidates`](@ref). The first constrained generation builds a
shared prefix tree. Each request tracks its own position. A plan containing
a label and one of its extensions remains valid for scoring, but constrained
generation rejects it.

Set `top_logprobs=N` (0 through the vocabulary size) to add `model_logprob`
for the chosen token and `top_logprobs` for the N highest-scoring tokens to
each trace step. These are natural log probabilities over the original model
logits, before penalties, temperature or filtering. Entries contain `token_id`,
`hf_token_id` and `logprob`. The selected ID may lie outside the list.
Zero scores only the chosen ID. The default `nothing` skips scoring entirely.
"""
function generate_hf_text(
    bundle,
    prompt::AbstractString;
    cache::Symbol=:dynamic,
    max_new_tokens::Int=32,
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
    allowed_token_ids=nothing,
    allowed_token_sequences=nothing,
    logit_bias=nothing,
    top_logprobs=nothing,
    rng::AbstractRNG=default_rng(),
    sample_uniforms=nothing,
    stop_token_ids=nothing,
    stop_strings=nothing,
    decode_errors::Symbol=:replace,
    skip_special_tokens::Bool=true,
    on_token=nothing,
    on_text=nothing,
    capture_logits::Bool=false,
    capture_distribution::Bool=false,
    device=get_device(bundle.parameters),
)
    strategy in (:greedy, :sample, :config) || throw(ArgumentError(
        "strategy must be :greedy, :sample, or :config",
    ))
    cache in (:full, :dynamic, :static) || throw(ArgumentError(
        "cache must be :full, :dynamic, or :static",
    ))
    decode_errors in (:strict, :replace) || throw(ArgumentError(
        "decode_errors must be :strict or :replace",
    ))
    model = bundle.model
    tokenizer = bundle.tokenizer
    tokenizer isa Union{HFQwen3Tokenizer,HFGPT2Tokenizer} || throw(ArgumentError(
        "generate_hf_text requires an imported HuggingFace tokenizer bundle",
    ))
    generation_config = hasproperty(bundle, :generation_config) ?
        bundle.generation_config : hf_generation_config(tokenizer)
    resolved_strategy = strategy === :config ?
        (generation_config.do_sample ? :sample : :greedy) : strategy
    sampling_overrides = temperature !== nothing || top_k !== nothing ||
        top_p !== nothing || min_p !== nothing
    resolved_strategy === :sample || (!sampling_overrides && sample_uniforms === nothing) ||
        throw(ArgumentError("sampling parameters require strategy=:sample or :config"))
    resolved_strategy === :sample || !capture_distribution || throw(ArgumentError(
        "capture_distribution requires sampled generation",
    ))
    sampling = if resolved_strategy === :sample
        _hf_sampling_options(
            temperature === nothing ? generation_config.temperature : temperature,
            top_k === nothing ? generation_config.top_k : top_k,
            top_p === nothing ? generation_config.top_p : top_p;
            min_p,
        )
    end
    uniforms = sample_uniforms === nothing ? nothing : collect(sample_uniforms)
    uniforms === nothing || length(uniforms) >= max_new_tokens || throw(ArgumentError(
        "sample_uniforms must contain at least max_new_tokens values",
    ))
    uniforms === nothing || all(
        value -> value isa Real && !(value isa Bool) &&
            isfinite(value) && 0 <= value < 1,
        uniforms,
    ) || throw(ArgumentError("sample_uniforms values must be finite and in [0, 1)"))
    prompt_ids = encode(tokenizer, prompt; add_special_tokens=false)
    _hf_generation_limits(model, length(prompt_ids), max_new_tokens)
    raw_stops = stop_token_ids === nothing ? tokenizer.eos_ids : stop_token_ids
    stops = _qwen3_stop_token_set(raw_stops, model.vocab_size)
    _qwen3_session_callback_preflight(on_token, "on_token")
    stream = _qwen3_text_stream(tokenizer, on_text; stop_strings, errors=decode_errors, skip_special_tokens)
    policy = _hf_repetition_policy(repetition_penalty, repetition_window, penalize_prompt;
        presence_penalty, frequency_penalty)
    controls = _hf_token_policy(model.vocab_size; allowed_token_ids, allowed_token_sequences, logit_bias)
    cursor = _hf_sequence_cursor(controls, max_new_tokens, stops)
    top_logprobs = _hf_logprob_count(top_logprobs, model.vocab_size)

    generated = copy(prompt_ids)
    new_ids = Int[]
    trace = NamedTuple[]
    state = bundle.states
    cache_state = nothing
    stop_reason = :length
    max_new_tokens == 0 && return (;
        prompt_ids,
        generated_ids=new_ids,
        token_ids=generated,
        completion="",
        text=decode(tokenizer, generated; errors=decode_errors, skip_special_tokens),
        stop_reason,
        strategy=resolved_strategy,
        trace=Tuple(trace),
        states=state,
        cache=cache_state,
    )

    repetition = _hf_repetition_history(policy, prompt_ids)
    workspace = resolved_strategy === :sample ? _SamplingWorkspace() : nothing
    host = cpu_device()
    logits = nothing
    if cache === :dynamic
        cache_state = init_kv_cache(model; batch_size=1)
        logits, cache_state, state = prefill(
            model,
            bundle.parameters,
            state,
            generated,
            cache_state;
            device,
            logits_to_keep=1,
        )
    elseif cache === :static
        cache_state = init_static_kv_cache(
            model;
            batch_size=1,
            dtype=eltype(bundle.parameters.token_embedding.weight),
            device,
        )
        logits, cache_state, state = prefill(
            model,
            bundle.parameters,
            state,
            generated,
            cache_state;
            device,
            logits_to_keep=1,
        )
    end

    for step in 1:max_new_tokens
        if cache === :full
            input = device(reshape(generated, length(generated), 1))
            logits, state = model(input, bundle.parameters, state)
        end
        token_policy = _hf_step_policy(controls, cursor)
        token_id, token_trace = if resolved_strategy === :greedy
            _hf_greedy_choice(logits, host, capture_logits; repetition, token_policy, top_logprobs)
        else
            _hf_sample_choice(
                logits,
                host,
                rng;
                sampling...,
                workspace,
                repetition,
                token_policy,
                top_logprobs,
                sample_uniform=uniforms === nothing ? nothing : uniforms[step],
                capture_logits,
                capture_distribution,
            )
        end
        push!(generated, token_id)
        push!(new_ids, token_id)
        push!(trace, merge((; step), token_trace))
        stop_reason = _qwen3_session_notify!(on_token, stream, token_id, stops,
                                              step == max_new_tokens, cursor)
        stop_reason === :length || break
        if step < max_new_tokens && cache !== :full
            logits, cache_state, state = decode_step(
                model,
                bundle.parameters,
                state,
                token_id,
                cache_state;
                device,
            )
        end
    end

    return (;
        prompt_ids,
        generated_ids=new_ids,
        token_ids=generated,
        _qwen3_decoded_text(tokenizer, prompt_ids, new_ids, generated, stream;
            errors=decode_errors, skip_special_tokens)...,
        stop_reason,
        strategy=resolved_strategy,
        trace=Tuple(trace),
        states=state,
        cache=cache_state,
    )
end
