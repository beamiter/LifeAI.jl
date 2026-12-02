"""Architecture metadata for the official fixed-loop Inkling 2 Mini checkpoint."""
struct Inkling2MiniConfig{T,V}
    text::T
    vision::V
    eos_id::Int
    image_id::Int
end

function load_hf_inkling2_mini_config(path::AbstractString)
    config = _json_object(isdir(path) ? joinpath(path, "config.json") : path)
    get(config, "model_type", nothing) == "inkling2_loop" ||
        throw(ArgumentError("expected an Inkling 2 loop checkpoint"))
    quant = config["quantization_config"]
    (quant["quant_method"], quant["quant_algo"]) == ("modelopt", "NVFP4") ||
        throw(ArgumentError("expected the official NVFP4 checkpoint"))
    t, v = config["text_config"], config["vision_config"]
    loop = t["loop_config"]
    get(loop, "is_varloop", false) === false &&
        get(t, "n_shared_experts", 0) == 0 &&
        get(t, "scoring_func", "sigmoid") == "sigmoid" &&
        get(t, "attn_res_normalize_values", true) === true &&
        get(t, "use_value_norm_no_gamma", true) === true &&
        get(t, "use_gate_bias", true) === true &&
        get(t, "q_bias", false) === false && get(t, "o_bias", false) === false ||
        throw(ArgumentError("unsupported Inkling 2 text configuration"))
    get(v, "projector_bias", false) === false && get(v, "hidden_act", "gelu") == "gelu" &&
        get(v, "num_channels", 3) == 3 ||
        throw(ArgumentError("unsupported Inkling 2 vision configuration"))

    layers = Int(t["num_hidden_layers"])
    local_ids = Int.(t["local_layer_ids"])
    all(i -> 0 <= i < layers, local_ids) && allunique(local_ids) ||
        throw(ArgumentError("invalid Inkling 2 sliding layer indices"))
    text = (
        hidden=Int(t["hidden_size"]), layers=layers, vocab=Int(t["vocab_size"]),
        output_vocab=Int(t["unpadded_vocab_size"]), max_context=Int(t["model_max_length"]),
        heads=Int(t["num_attention_heads"]), kv_heads=Int(t["num_key_value_heads"]),
        head_dim=Int(t["head_dim"]), local_heads=Int(t["swa_num_attention_heads"]),
        local_kv_heads=Int(t["swa_num_key_value_heads"]), local_dim=Int(t["swa_head_dim"]),
        sliding=BitVector(i in local_ids for i in 0:layers-1),
        window=Int(t["sliding_window_size"]), relative_dim=Int(t["d_rel"]),
        relative_extent=Int(t["rel_extent"]), conv=Int(t["sconv_kernel_size"]),
        block=Int(t["n_layers_per_attn_res_block"]), core_start=Int(loop["core_start"]),
        core_end=Int(loop["core_end"]), passes=Int(loop["num_passes"]),
        rank=Int(loop["gate_rank"]), experts=Int(t["n_routed_experts"]),
        top_k=Int(t["num_experts_per_tok"]), intermediate=Int(t["intermediate_size"]),
        eps=Float32(t["rms_norm_eps"]), qk_clip=Float32(t["qk_l2_clip_threshold"]),
        relative_clip=Float32(t["rel_l2_clip_threshold"]), log_floor=Int(t["log_scaling_n_floor"]),
        log_alpha=Float32(t["log_scaling_alpha"]), route_scale=Float32(t["route_scale"]),
        gate_cap=Float32(t["mlp_gate_softcap"]), up_cap=Float32(t["mlp_up_softcap"]),
        logit_cap=Float32(t["final_logit_softcapping"]),
    )
    rope = get(v, "rope_parameters", nothing)
    vision = (
        hidden=Int(v["hidden_size"]), layers=Int(v["num_hidden_layers"]),
        heads=Int(v["num_attention_heads"]), patch=Int(v["native_patch_size"]),
        merge=Int(v["adapter_merge_size"]), position_grid=Int(v["posemb_grid_size"]),
        intermediate=Int(get(v, "intermediate_size", v["hidden_size"] * v["mlp_ratio"])),
        projection=Int(v["projection_hidden_dim"]), eps=Float32(v["layer_norm_eps"]),
        theta=rope === nothing ? 10000f0 : Float32(rope["rope_theta"]),
    )
    eos_id = _hf_one_based_token_id(config["eos_token_id"], "Inkling 2 EOS")
    image_id = _hf_one_based_token_id(get(config, "image_token_id", 200054), "Inkling 2 image token")
    all(x -> x > 0, (text.hidden, text.layers, text.max_context, text.heads, text.kv_heads, text.head_dim,
        text.local_heads, text.local_kv_heads, text.local_dim, text.window, text.relative_dim,
        text.relative_extent, text.conv, text.block, text.passes, text.rank, text.experts,
        text.intermediate, text.log_floor, vision.hidden, vision.layers, vision.heads, vision.patch,
        vision.merge, vision.position_grid, vision.intermediate, vision.projection)) &&
        text.heads % text.kv_heads == 0 && text.local_heads % text.local_kv_heads == 0 &&
        0 < text.core_start < text.core_end <= text.layers &&
        text.core_start % text.block == text.core_end % text.block == 0 &&
        0 < text.top_k <= text.experts &&
        max(eos_id, image_id) <= text.output_vocab <= text.vocab &&
        text.hidden % 16 == text.intermediate % 16 == 0 &&
        vision.hidden % (4vision.heads) == 0 && v["text_hidden_size"] == text.hidden &&
        all(x -> isfinite(x) && x > 0, (text.eps, text.qk_clip, text.relative_clip, text.route_scale,
            text.gate_cap, text.up_cap, text.logit_cap, vision.eps, vision.theta)) &&
        isfinite(text.log_alpha) && text.log_alpha >= 0 ||
        throw(ArgumentError("invalid Inkling 2 dimensions or scales"))
    return Inkling2MiniConfig(text, vision, eos_id, image_id)
end

struct _Inkling2NVFP4Experts{A,S,D,N}
    packed::A
    scales::A
    factors::S
    device_factors::D
    native_scales::N
end

_Inkling2NVFP4Experts(packed, scales, factors, device_factors) =
    _Inkling2NVFP4Experts(packed, scales, factors, device_factors, nothing)

_Inkling2NVFP4Experts(packed, scales, factors) =
    _Inkling2NVFP4Experts(packed, scales, factors, factors)

struct _Inkling2MXFP8Experts{A}
    packed::A
    scales::A
end

struct _Inkling2ResidentExperts{A}
    weight::A
end

_inkling2_resident_experts(experts) =
    throw(ArgumentError("expert_backend=:bf16 requires CUDA-resident Inkling 2 weights"))

_inkling2_load_native_runtime(device, native_library_dir) =
    throw(ArgumentError("expert_backend=:native requires the LifeAI CUDA extension"))

_inkling2_prepare_native_experts(model, runtime) =
    throw(ArgumentError("expert_backend=:native requires the LifeAI CUDA extension"))

struct Inkling2MiniModel{C,T,V,D}
    config::C
    text::T
    vision::V
    device::D
end

function _inkling2_tensor_location(reader, name, shape, dtype)
    loc = _reader_location(reader, name)
    Tuple(loc.shape) == shape ||
        throw(DimensionMismatch("Inkling 2 tensor `$name` has shape $(loc.shape), expected $shape"))
    if dtype === Float32
        loc.dtype in ("BF16", "F32") || throw(ArgumentError("expected floating point tensor `$name`"))
    else
        loc.dtype == dtype || throw(ArgumentError("expected $dtype tensor `$name`"))
    end
    return loc
end

function _inkling2_tensor(reader, name, shape)
    _inkling2_tensor_location(reader, name, shape, Float32)
    return read_safetensors_tensor(reader, name; target_dtype=Float32)
end

function _inkling2_load_experts(reader, prefix, output, input, experts, device;
        retain_native_scales::Bool=false)
    function read_packed(name, shape, dtype)
        location = _inkling2_tensor_location(reader, name, shape, dtype)
        # Work in the serialized order so each expert is contiguous and the
        # 19 GB checkpoint can be transferred without a host-side transpose.
        return device(reshape(_read_safetensors_storage(location, name), reverse(shape)))
    end
    if _reader_location(reader, prefix).dtype == "F8_E4M3"
        input % 32 == 0 || throw(DimensionMismatch("MXFP8 input width must be divisible by 32"))
        packed = read_packed(prefix, (experts, output, input), "F8_E4M3")
        scales = read_packed(prefix * "_scale", (experts, output, input ÷ 32), "U8")
        return _Inkling2MXFP8Experts(packed, scales)
    end
    packed = read_packed(prefix, (experts, output, input ÷ 2), "U8")
    scales = read_packed(prefix * "_scale", (experts, output, input ÷ 16), "F8_E4M3")
    amax = _inkling2_tensor(reader, prefix * "_amax", (experts,))
    denominator_tensor = _inkling2_tensor(reader, prefix * "_outer_scale_denominator", (1,))
    denominator = only(denominator_tensor)
    factors = amax ./ denominator
    isfinite(denominator) && denominator > 0 && all(x -> isfinite(x) && x >= 0, factors) ||
        throw(ArgumentError("invalid Inkling 2 NVFP4 outer scales in `$prefix`"))
    # Native kernels apply these operands separately to match checkpoint arithmetic.
    native_scales = retain_native_scales ? (; amax=device(amax), denominator=device(denominator_tensor)) : nothing
    return _Inkling2NVFP4Experts(packed, scales, factors, device(factors), native_scales)
end

_inkling2_heads(c, sliding) = sliding ?
    (c.local_dim, c.local_heads, c.local_kv_heads) : (c.head_dim, c.heads, c.kv_heads)

function _inkling2_load_layer(reader, take, c, i, device, expert_backend)
    p = "model.llm.layers.$i"
    h, r, k = c.hidden, c.relative_dim, c.conv
    sliding = c.sliding[i+1]
    d, heads, kv_heads = _inkling2_heads(c, sliding)
    qsize, kvsize = d * heads, d * kv_heads
    extent = sliding ? c.window : c.relative_extent
    weight(name, shape) = take("$p.$name", shape)
    conv(name, width) = reshape(weight("$name.weight", (width, 1, k)), width, k)
    kv_conv(name) = sliding ?
        (static=conv("attn.$name", kvsize), dynamic=nothing) :
        (static=permutedims(weight("attn.$name.static_w", (k, kvsize))),
            dynamic=weight("attn.$name.weight_proj", (k * kv_heads, h)))
    # These four projections share the query input in every pass. Sliding
    # attention also shares its K/V input except when cross-pass messages apply.
    query_projections = (
        weight("attn.wq_du.weight", (qsize, h)),
        weight("attn.wr_du.weight", (heads*r, h)),
        weight("attn.attn_sink_proj.weight", (heads, h)),
        weight("attn.gate_attn.weight", (qsize, h)),
    )
    k_proj = weight("attn.wk_dv.weight", (kvsize, h))
    v_proj = weight("attn.wv_dv.weight", (kvsize, h))
    if sliding
        input_proj = vcat(query_projections..., k_proj, v_proj)
        shared_rows = size(input_proj, 1) - 2kvsize
        k_proj = view(input_proj, shared_rows+1:shared_rows+kvsize, :)
        v_proj = view(input_proj, shared_rows+kvsize+1:size(input_proj,1), :)
    else
        input_proj = vcat(query_projections...)
    end
    attn = (
        input_proj=input_proj, k=k_proj, v=v_proj, o=weight("attn.wo_ud.weight", (h, qsize)),
        l2q=permutedims(weight("attn.q_l2_clip.scale", (heads, d))),
        l2rel=permutedims(weight("attn.rel_l2_clip.scale", (heads, r))),
        rel_proj=permutedims(weight("attn.rel_logits_proj.proj", (r, extent))),
        kconv=kv_conv("k_sconv"), vconv=kv_conv("v_sconv"),
    )
    norm = sliding ? (weight("attn_norm.weight", (h,)),) :
        map(n -> weight("$(n)_input_norm.weight", (h,)), ("q", "k", "v"))
    queries = i == 0 ? nothing : sliding ?
        reshape(take("model.llm.attn_res.attn_queries.$(i-1)", (h,)), h, 1) :
        permutedims(take("model.llm.attn_res.attn_queries.$(i-1)", (3, h)))
    controllers = c.core_start <= i < c.core_end ?
        map(("attn", "k", "v", "mlp")) do name
            prefix = "controllers.$name"
            (down=weight("$prefix.down_weight", (c.rank, 2h)),
                forget=weight("$prefix.forget_weight", (h, c.rank)),
                gain=weight("$prefix.gain_weight", (h, c.rank)))
        end : nothing
    function experts(name, output, input)
        weight = _inkling2_load_experts(reader, "$p.mlp.experts.$name", output, input, c.experts, device;
            retain_native_scales=expert_backend === :native)
        return expert_backend === :bf16 ? _inkling2_resident_experts(weight) : weight
    end
    return (
        attn=attn, norm=norm, queries=queries, controllers=controllers,
        attn_conv=conv("attn_sconv", h), mlp_conv=conv("mlp_sconv", h),
        mlp_norm=weight("mlp_norm.weight", (h,)),
        mlp_query=reshape(take("model.llm.attn_res.mlp_queries.$i", (h,)), h, 1),
        router=weight("mlp.gate.weight", (c.experts, h)), router_bias=weight("mlp.gate.bias", (c.experts,)),
        gate_up=experts("w13_weight", 2c.intermediate, h),
        down=experts("w2_weight", h, c.intermediate),
    )
end

"""
    load_hf_inkling2_mini(path; device=identity, vision=true, expert_backend=:packed,
        native_library_dir=nothing, on_layer=nothing)

Load the original Thinking Machines checkpoint. `:packed` keeps the NVFP4
and MXFP8 experts compressed. On supported CUDA devices, single-token decode
uses packed Float32 GEMV and prefill chunks of at least 16 tokens use BF16
grouped GEMM with transient expansion of active experts. `:reference` selects
the Float32 expert implementation that expands selected experts per forward.
`:bf16` pre-expands CUDA experts to BF16 for grouped GEMMs and uses more VRAM.
`:native` opts into native NVFP4/MXFP8 grouped prefill for supported chunk sizes,
with packed experts for other chunks and decode. Supply a local library bundle
as `native_library_dir`. This backend requires an SM120 CUDA device, one default
Julia thread, and blocking CUDA.jl synchronization.
"""
function load_hf_inkling2_mini(path::AbstractString; device=identity, vision::Bool=true,
        expert_backend::Symbol=:packed, native_library_dir::Union{Nothing,AbstractString}=nothing,
        on_layer=nothing)
    expert_backend in (:packed, :bf16, :reference, :native) ||
        throw(ArgumentError("Inkling 2 expert_backend must be :packed, :bf16, :reference or :native"))
    runtime = nothing
    if expert_backend === :native
        native_library_dir !== nothing && !isempty(native_library_dir) ||
            throw(ArgumentError("expert_backend=:native requires native_library_dir"))
        runtime = _inkling2_load_native_runtime(device, native_library_dir)
    elseif native_library_dir !== nothing
        throw(ArgumentError("native_library_dir requires expert_backend=:native"))
    end
    config = load_hf_inkling2_mini_config(path)
    c, v = config.text, config.vision
    expert_backend === :bf16 && c.experts > 1024 &&
        throw(ArgumentError("Inkling 2 BF16 expert routing supports at most 1,024 experts"))
    reader = open_safetensors_reader(path)
    take(name, shape) = device(_inkling2_tensor(reader, name, shape))
    layers = map(0:c.layers-1) do i
        layer = _inkling2_load_layer(reader, take, c, i, device, expert_backend)
        on_layer === nothing || on_layer(i+1, c.layers)
        layer
    end
    h, core = c.hidden, c.core_end - c.core_start
    q = permutedims(take("model.llm.middle_cycle_cross_pass_queries", (2core, h)))
    kv = permutedims(take("model.llm.middle_cycle_cross_pass_kv_queries", (2core, h)))
    messages = [hcat(q[:,2i-1], kv[:,2i-1:2i], q[:,2i]) for i in 1:core]
    # Keep only real vocabulary rows in the output projection.
    output = _inkling2_tensor(reader, "model.llm.unembed.weight", (c.vocab, h))
    text = (
        layers=layers, embedding=permutedims(take("model.llm.embed.weight", (c.vocab, h))),
        embed_norm=take("model.llm.embed_norm.weight", (h,)),
        output=device(output[1:c.output_vocab,:]), norm=take("model.llm.norm.weight", (h,)),
        output_query=reshape(take("model.llm.attn_res.output_query", (h,)), h, 1),
        messages=messages, expert_backend=expert_backend,
    )
    vision_weights = vision ? _inkling2_load_vision(take, v, h) : nothing
    model = Inkling2MiniModel(config, text, vision_weights, device)
    return expert_backend === :native ? _inkling2_prepare_native_experts(model, runtime) : model
end
