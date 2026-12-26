using BFloat16s: BFloat16
using JSON3
using Lux
using Random: Xoshiro
using SHA: sha256

const _SAFETENSORS_MAX_HEADER_BYTES = 100_000_000
const _SAFETENSORS_DTYPES = Dict("BF16" => 2, "F32" => 4, "U8" => 1, "F8_E4M3" => 1)

function _qwen3_parameter_count_int(count::BigInt, label::AbstractString)
    0 <= count <= typemax(Int) || throw(ArgumentError(
        "$label exceeds the host integer range",
    ))
    return Int(count)
end

function _qwen3_spec_string(value, label::AbstractString)
    value isa AbstractString || throw(ArgumentError("$label must be a string"))
    resolved = String(value)
    isempty(resolved) && throw(ArgumentError("$label must not be empty"))
    return resolved
end

function _qwen3_spec_nonnegative_int(value, label::AbstractString)
    resolved = _strict_host_int(value, label)
    resolved >= 0 || throw(ArgumentError("$label must be non-negative"))
    return resolved
end

function _qwen3_spec_positive_int(value, label::AbstractString)
    resolved = _strict_host_int(value, label)
    resolved > 0 || throw(ArgumentError("$label must be positive"))
    return resolved
end

function _qwen3_spec_positive_float32(value, label::AbstractString)
    value isa Real && !(value isa Bool) || throw(ArgumentError(
        "$label must be a real number",
    ))
    resolved = try
        Float32(value)
    catch error
        error isa InterruptException && rethrow()
        throw(ArgumentError(
            "$label must be positive and finite at Float32 precision",
        ))
    end
    isfinite(resolved) && resolved > 0 || throw(ArgumentError(
        "$label must be positive and finite at Float32 precision",
    ))
    return resolved
end

function _qwen3_spec_attention_geometry(
    prefix::AbstractString,
    num_heads::Int,
    num_kv_heads::Int,
    head_dim::Int,
)
    query_width = BigInt(num_heads) * head_dim
    query_width <= typemax(Int) || throw(ArgumentError(
        "$prefix query projection width exceeds the host integer range",
    ))
    kv_width = BigInt(num_kv_heads) * head_dim
    kv_width <= typemax(Int) || throw(ArgumentError(
        "$prefix key/value projection width exceeds the host integer range",
    ))
    num_heads % num_kv_heads == 0 || throw(ArgumentError(
        "$prefix num_heads must be divisible by num_kv_heads",
    ))
    return nothing
end

"""
    Qwen3DenseSpec

Frozen architecture and provenance metadata for one official Qwen3 dense
checkpoint family member. `max_position_embeddings` is the checkpoint's native
RoPE limit; a loader may still choose a smaller runtime `max_seq_len`. Qwen3's
query and key/value projection widths are derived independently from `d_model`
as `num_heads * head_dim` and `num_kv_heads * head_dim`, respectively.
"""
struct Qwen3DenseSpec
    variant::Symbol
    model_id::String
    revision::String
    config_sha256::String
    vocab_size::Int
    d_model::Int
    mlp_hidden_dim::Int
    num_layers::Int
    num_heads::Int
    num_kv_heads::Int
    head_dim::Int
    rms_norm_epsilon::Float32
    rope_theta::Float32
    max_position_embeddings::Int
    tie_embeddings::Bool

    function Qwen3DenseSpec(
        variant,
        model_id,
        revision,
        config_sha256,
        vocab_size,
        d_model,
        mlp_hidden_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_norm_epsilon,
        rope_theta,
        max_position_embeddings,
        tie_embeddings,
    )
        variant isa Symbol || throw(ArgumentError(
            "Qwen3 dense variant must be a Symbol",
        ))
        tie_embeddings isa Bool || throw(ArgumentError(
            "Qwen3 dense tie_embeddings must be a Bool",
        ))
        prefix = "Qwen3 dense"
        resolved_model_id = _qwen3_spec_string(model_id, "$prefix model_id")
        resolved_revision = _qwen3_spec_string(revision, "$prefix revision")
        resolved_config_sha256 = _qwen3_spec_string(
            config_sha256,
            "$prefix config_sha256",
        )
        resolved_vocab_size = _qwen3_spec_positive_int(
            vocab_size,
            "$prefix vocab_size",
        )
        resolved_d_model = _qwen3_spec_positive_int(d_model, "$prefix d_model")
        resolved_mlp_hidden_dim = _qwen3_spec_positive_int(
            mlp_hidden_dim,
            "$prefix mlp_hidden_dim",
        )
        resolved_num_layers = _qwen3_spec_positive_int(
            num_layers,
            "$prefix num_layers",
        )
        resolved_num_heads = _qwen3_spec_positive_int(
            num_heads,
            "$prefix num_heads",
        )
        resolved_num_kv_heads = _qwen3_spec_positive_int(
            num_kv_heads,
            "$prefix num_kv_heads",
        )
        resolved_head_dim = _qwen3_spec_positive_int(
            head_dim,
            "$prefix head_dim",
        )
        resolved_rms_norm_epsilon = _qwen3_spec_positive_float32(
            rms_norm_epsilon,
            "$prefix rms_norm_epsilon",
        )
        resolved_rope_theta = _qwen3_spec_positive_float32(
            rope_theta,
            "$prefix rope_theta",
        )
        resolved_max_position_embeddings = _qwen3_spec_positive_int(
            max_position_embeddings,
            "$prefix max_position_embeddings",
        )
        _qwen3_spec_attention_geometry(
            prefix,
            resolved_num_heads,
            resolved_num_kv_heads,
            resolved_head_dim,
        )
        return new(
            variant,
            resolved_model_id,
            resolved_revision,
            resolved_config_sha256,
            resolved_vocab_size,
            resolved_d_model,
            resolved_mlp_hidden_dim,
            resolved_num_layers,
            resolved_num_heads,
            resolved_num_kv_heads,
            resolved_head_dim,
            resolved_rms_norm_epsilon,
            resolved_rope_theta,
            resolved_max_position_embeddings,
            tie_embeddings,
        )
    end
end

"""One immutable safetensors shard in an official Qwen3 MoE checkpoint."""
struct Qwen3MoEShardSpec
    filename::String
    bytes::Int
    sha256::String

    function Qwen3MoEShardSpec(filename, bytes, sha256)
        resolved_bytes = _strict_host_int(bytes, "Qwen3 MoE shard bytes")
        resolved_bytes >= 0 || throw(ArgumentError(
            "Qwen3 MoE shard bytes must be non-negative",
        ))
        return new(
            _qwen3_spec_string(filename, "Qwen3 MoE shard filename"),
            resolved_bytes,
            _qwen3_spec_string(sha256, "Qwen3 MoE shard sha256"),
        )
    end
end

"""
    Qwen3MoECheckpointSpec

Frozen architecture, provenance, index, and shard metadata for the official
`Qwen/Qwen3-30B-A3B` checkpoint. File hashes refer to the immutable Hugging
Face revision, never the moving `main` branch. Attention projection widths may
differ from `d_model` and are derived from the explicit head geometry.
"""
struct Qwen3MoECheckpointSpec
    variant::Symbol
    model_id::String
    revision::String
    config_sha256::String
    index_sha256::String
    index_tensor_count::Int
    tensor_bytes::Int
    shard_payload_bytes::Int
    vocab_size::Int
    d_model::Int
    dense_mlp_hidden_dim::Int
    moe_hidden_dim::Int
    num_layers::Int
    num_heads::Int
    num_kv_heads::Int
    head_dim::Int
    num_experts::Int
    experts_per_token::Int
    max_position_embeddings::Int
    shards::Tuple

    function Qwen3MoECheckpointSpec(
        variant,
        model_id,
        revision,
        config_sha256,
        index_sha256,
        index_tensor_count,
        tensor_bytes,
        shard_payload_bytes,
        vocab_size,
        d_model,
        dense_mlp_hidden_dim,
        moe_hidden_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        num_experts,
        experts_per_token,
        max_position_embeddings,
        shards,
    )
        variant isa Symbol || throw(ArgumentError(
            "Qwen3 MoE checkpoint variant must be a Symbol",
        ))
        shards isa Tuple || throw(ArgumentError(
            "Qwen3 MoE checkpoint shards must be a tuple",
        ))
        all(shard -> shard isa Qwen3MoEShardSpec, shards) || throw(ArgumentError(
            "Qwen3 MoE checkpoint shards must contain Qwen3MoEShardSpec values",
        ))
        length(Set(shard.filename for shard in shards)) == length(shards) ||
            throw(ArgumentError(
                "Qwen3 MoE checkpoint shard filenames must be unique",
            ))
        prefix = "Qwen3 MoE checkpoint"
        resolved_model_id = _qwen3_spec_string(model_id, "$prefix model_id")
        resolved_revision = _qwen3_spec_string(revision, "$prefix revision")
        resolved_config_sha256 = _qwen3_spec_string(
            config_sha256,
            "$prefix config_sha256",
        )
        resolved_index_sha256 = _qwen3_spec_string(
            index_sha256,
            "$prefix index_sha256",
        )
        resolved_index_tensor_count = _qwen3_spec_nonnegative_int(
            index_tensor_count,
            "$prefix index_tensor_count",
        )
        resolved_tensor_bytes = _qwen3_spec_nonnegative_int(
            tensor_bytes,
            "$prefix tensor_bytes",
        )
        resolved_shard_payload_bytes = _qwen3_spec_nonnegative_int(
            shard_payload_bytes,
            "$prefix shard_payload_bytes",
        )
        resolved_vocab_size = _qwen3_spec_positive_int(
            vocab_size,
            "$prefix vocab_size",
        )
        resolved_d_model = _qwen3_spec_positive_int(d_model, "$prefix d_model")
        resolved_dense_mlp_hidden_dim = _qwen3_spec_positive_int(
            dense_mlp_hidden_dim,
            "$prefix dense_mlp_hidden_dim",
        )
        resolved_moe_hidden_dim = _qwen3_spec_positive_int(
            moe_hidden_dim,
            "$prefix moe_hidden_dim",
        )
        resolved_num_layers = _qwen3_spec_positive_int(
            num_layers,
            "$prefix num_layers",
        )
        resolved_num_heads = _qwen3_spec_positive_int(
            num_heads,
            "$prefix num_heads",
        )
        resolved_num_kv_heads = _qwen3_spec_positive_int(
            num_kv_heads,
            "$prefix num_kv_heads",
        )
        resolved_head_dim = _qwen3_spec_positive_int(
            head_dim,
            "$prefix head_dim",
        )
        resolved_num_experts = _qwen3_spec_positive_int(
            num_experts,
            "$prefix num_experts",
        )
        resolved_experts_per_token = _qwen3_spec_positive_int(
            experts_per_token,
            "$prefix experts_per_token",
        )
        resolved_max_position_embeddings = _qwen3_spec_positive_int(
            max_position_embeddings,
            "$prefix max_position_embeddings",
        )
        _qwen3_spec_attention_geometry(
            prefix,
            resolved_num_heads,
            resolved_num_kv_heads,
            resolved_head_dim,
        )
        resolved_experts_per_token <= resolved_num_experts || throw(ArgumentError(
            "$prefix experts_per_token must not exceed num_experts",
        ))
        shard_byte_sum = sum(
            (BigInt(shard.bytes) for shard in shards);
            init=BigInt(0),
        )
        resolved_shard_byte_sum = _qwen3_parameter_count_int(
            shard_byte_sum,
            "$prefix shard payload byte count",
        )
        resolved_shard_payload_bytes == resolved_shard_byte_sum ||
            throw(ArgumentError(
                "$prefix shard_payload_bytes must equal sum(shard.bytes)",
            ))
        return new(
            variant,
            resolved_model_id,
            resolved_revision,
            resolved_config_sha256,
            resolved_index_sha256,
            resolved_index_tensor_count,
            resolved_tensor_bytes,
            resolved_shard_payload_bytes,
            resolved_vocab_size,
            resolved_d_model,
            resolved_dense_mlp_hidden_dim,
            resolved_moe_hidden_dim,
            resolved_num_layers,
            resolved_num_heads,
            resolved_num_kv_heads,
            resolved_head_dim,
            resolved_num_experts,
            resolved_experts_per_token,
            resolved_max_position_embeddings,
            shards,
        )
    end
end

const _QWEN3_30B_A3B_SPEC = Qwen3MoECheckpointSpec(
    :qwen3_30b_a3b,
    "Qwen/Qwen3-30B-A3B",
    "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    "2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297",
    "df0d481ec595c55a0ba58426d517390c6214a566ec4ff1c8fc4bbce9f57b3c24",
    18_867,
    61_064_245_248,
    61_066_575_648,
    151_936,
    2_048,
    6_144,
    768,
    48,
    32,
    4,
    128,
    128,
    8,
    40_960,
    (
        Qwen3MoEShardSpec(
            "model-00001-of-00016.safetensors",
            3_999_417_504,
            "454e77b346a61bfb201d54df60e15158838cf930617ee135113556204f2802b5",
        ),
        Qwen3MoEShardSpec(
            "model-00002-of-00016.safetensors",
            3_999_974_192,
            "47f015d6e5bb1782a834d75c06113c5e8c77ddca1cb7daf89686a4ec0deda19e",
        ),
        Qwen3MoEShardSpec(
            "model-00003-of-00016.safetensors",
            3_997_360_832,
            "ac0bf5990f2da995c1e8b77a3149dee71900b4fe1b8a614231dea9647193d96b",
        ),
        Qwen3MoEShardSpec(
            "model-00004-of-00016.safetensors",
            3_999_975_056,
            "89b01fd34a683c70fdb7f22c2e7090538d65063335ba0db46f3654642b17d1e5",
        ),
        Qwen3MoEShardSpec(
            "model-00005-of-00016.safetensors",
            3_999_975_400,
            "9849eb3584d928e35bf5956ccfd91b64207467e1fad8304aae68dc4d92d6d6d9",
        ),
        Qwen3MoEShardSpec(
            "model-00006-of-00016.safetensors",
            3_999_975_400,
            "f7a0f1525557d740158fb692986ad43506e1b5901e7406ae65808c6457bc53ad",
        ),
        Qwen3MoEShardSpec(
            "model-00007-of-00016.safetensors",
            3_999_975_472,
            "920702a50f27a009e5f676da3b02978dbd794f6ad7854f301d709136154c1a84",
        ),
        Qwen3MoEShardSpec(
            "model-00008-of-00016.safetensors",
            3_997_362_064,
            "a85bf0cc8a8047c116172d4c08cf4792eb59d4375032708ba3e1a7ffca0f708a",
        ),
        Qwen3MoEShardSpec(
            "model-00009-of-00016.safetensors",
            3_999_975_408,
            "25cd8aaed86b8e17685efb152912f92448ea3fffb1bdc247f257f04d05907604",
        ),
        Qwen3MoEShardSpec(
            "model-00010-of-00016.safetensors",
            3_999_975_400,
            "7c3307ee214797c4bc61c0994f81d690e768150df5f14d18edf84e53ba4810dc",
        ),
        Qwen3MoEShardSpec(
            "model-00011-of-00016.safetensors",
            3_999_975_408,
            "c658cad2842d36fa4c7c7f726f8515dc5670a3d80c94e13257d4e322ffe61988",
        ),
        Qwen3MoEShardSpec(
            "model-00012-of-00016.safetensors",
            3_987_400_496,
            "8cb898bc5e78492600053d1105c9ff61d7a719f5cc2802df63e41535a652cc26",
        ),
        Qwen3MoEShardSpec(
            "model-00013-of-00016.safetensors",
            3_997_353_632,
            "599594421f314cb8e8ab4474db0eb490cc6310585067e82d73821254b93319ce",
        ),
        Qwen3MoEShardSpec(
            "model-00014-of-00016.safetensors",
            3_999_975_400,
            "66d3294e9976b5f01d117a0a0bed768f128a8898eb6937e224d051de2961d363",
        ),
        Qwen3MoEShardSpec(
            "model-00015-of-00016.safetensors",
            3_999_975_400,
            "2fe000da4fc7399ff6303bb0daec8c415a5d850f5ea53863392758c77fc37664",
        ),
        Qwen3MoEShardSpec(
            "model-00016-of-00016.safetensors",
            1_087_928_584,
            "0c979e314faf06e94a5e1841abd285d4e26e763c79c1abe7710d543192d9da48",
        ),
    ),
)

"""Return the frozen official Qwen3-30B-A3B checkpoint contract."""
qwen3_moe_checkpoint_spec() = _QWEN3_30B_A3B_SPEC

"""Return the exact parameter count implied by the MoE checkpoint spec."""
function qwen3_moe_parameter_count(
    spec::Qwen3MoECheckpointSpec=qwen3_moe_checkpoint_spec(),
)
    d_model = BigInt(spec.d_model)
    query_dim = BigInt(spec.num_heads) * spec.head_dim
    kv_dim = BigInt(spec.num_kv_heads) * spec.head_dim
    embeddings_and_head = 2 * BigInt(spec.vocab_size) * d_model
    attention = 2 * query_dim * d_model +
        2 * kv_dim * d_model +
        2 * BigInt(spec.head_dim)
    norms = 2 * d_model
    router = BigInt(spec.num_experts) * d_model
    experts = 3 * BigInt(spec.num_experts) * d_model * spec.moe_hidden_dim
    count = embeddings_and_head +
        spec.num_layers * (attention + norms + router + experts) +
        d_model
    return _qwen3_parameter_count_int(count, "Qwen3 MoE parameter count")
end

const _QWEN3_DENSE_SPECS = (
    Qwen3DenseSpec(
        :qwen3_0_6b,
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
        151_936,
        1_024,
        3_072,
        28,
        16,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        true,
    ),
    Qwen3DenseSpec(
        :qwen3_1_7b,
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
        151_936,
        2_048,
        6_144,
        28,
        16,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        true,
    ),
    Qwen3DenseSpec(
        :qwen3_4b,
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
        151_936,
        2_560,
        9_728,
        36,
        32,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        true,
    ),
    Qwen3DenseSpec(
        :qwen3_8b,
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
        "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
        151_936,
        4_096,
        12_288,
        36,
        32,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        false,
    ),
    Qwen3DenseSpec(
        :qwen3_14b,
        "Qwen/Qwen3-14B",
        "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
        151_936,
        5_120,
        17_408,
        40,
        40,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        false,
    ),
    Qwen3DenseSpec(
        :qwen3_32b,
        "Qwen/Qwen3-32B",
        "9216db5781bf21249d130ec9da846c4624c16137",
        "97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb",
        151_936,
        5_120,
        25_600,
        64,
        64,
        8,
        128,
        1.0f-6,
        1.0f6,
        40_960,
        false,
    ),
)

"""Return the frozen Week 11 specifications for all six official Qwen3 dense sizes."""
qwen3_dense_specs() = _QWEN3_DENSE_SPECS

function _qwen3_variant_key(value)
    if value isa Symbol
        any(spec -> spec.variant === value, _QWEN3_DENSE_SPECS) && return value
    end
    text = lowercase(String(value))
    text = replace(text, "qwen/" => "", "qwen3-" => "", "." => "_", "-" => "_")
    startswith(text, "qwen3_") && (text = text[7:end])
    return Symbol("qwen3_" * text)
end

"""
    qwen3_dense_spec(variant)

Look up an official dense-family specification by canonical symbol, model id,
or short size such as `"4B"`.
"""
function qwen3_dense_spec(variant::Union{Symbol,AbstractString})
    key = _qwen3_variant_key(variant)
    for spec in _QWEN3_DENSE_SPECS
        spec.variant === key && return spec
    end
    supported = join((String(spec.variant) for spec in _QWEN3_DENSE_SPECS), ", ")
    throw(ArgumentError(
        "unknown Qwen3 dense variant $(repr(variant)); supported variants: $supported",
    ))
end

function _qwen3_requested_max_seq_len(value)
    value === nothing && return nothing
    requested = _strict_host_int(value, "max_seq_len")
    requested > 0 || throw(ArgumentError("max_seq_len must be positive"))
    return requested
end

function _qwen3_requested_dense_variant(value)
    value === nothing && return nothing
    value isa Union{Symbol,AbstractString} || throw(ArgumentError(
        "variant must be a symbol or string",
    ))
    return qwen3_dense_spec(value)
end

function _qwen3_weight_dtype(value)
    value in (Float32, BFloat16) || throw(ArgumentError(
        "weight_dtype must be Float32 or BFloat16",
    ))
    return value
end

function _qwen3_dense_spec(
    vocab_size,
    d_model,
    mlp_hidden_dim,
    num_layers,
    num_heads,
    num_kv_heads,
    head_dim,
    rms_norm_epsilon,
    rope_theta,
    max_position_embeddings,
    tie_embeddings,
)
    for spec in _QWEN3_DENSE_SPECS
        values = (
            spec.vocab_size,
            spec.d_model,
            spec.mlp_hidden_dim,
            spec.num_layers,
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.rms_norm_epsilon,
            spec.rope_theta,
            spec.max_position_embeddings,
            spec.tie_embeddings,
        )
        values == (
            vocab_size,
            d_model,
            mlp_hidden_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            Float32(rms_norm_epsilon),
            Float32(rope_theta),
            max_position_embeddings,
            tie_embeddings,
        ) && return spec
    end
    return nothing
end

"""
    qwen3_dense_parameter_count(spec)

Return the exact number of trainable scalar parameters implied by an official
Qwen3 dense specification, including an untied LM head when present.
"""
function qwen3_dense_parameter_count(spec::Qwen3DenseSpec)
    d_model = BigInt(spec.d_model)
    query_dim = BigInt(spec.num_heads) * spec.head_dim
    kv_dim = BigInt(spec.num_kv_heads) * spec.head_dim
    embedding = BigInt(spec.vocab_size) * d_model
    attention = 2 * query_dim * spec.d_model +
        2 * kv_dim * spec.d_model +
        2 * BigInt(spec.head_dim)
    mlp = 3 * d_model * spec.mlp_hidden_dim
    norms = 2 * d_model
    final_norm = d_model
    lm_head = spec.tie_embeddings ? 0 : embedding
    count = embedding +
        spec.num_layers * (attention + mlp + norms) +
        final_norm +
        lm_head
    return _qwen3_parameter_count_int(count, "Qwen3 dense parameter count")
end

function _json_object(path::AbstractString)
    isfile(path) || throw(ArgumentError("JSON file does not exist: $path"))
    value = try
        JSON3.read(read(path, String))
    catch err
        throw(ArgumentError("invalid JSON in $path: $(sprint(showerror, err))"))
    end
    value isa JSON3.Object || throw(ArgumentError("JSON root must be an object: $path"))
    return value
end

function _json_required(object, name::AbstractString, path::AbstractString)
    haskey(object, name) || throw(ArgumentError("missing required field `$name` in $path"))
    return object[name]
end

function _required_int(object, name::AbstractString, path::AbstractString)
    value = _json_required(object, name, path)
    result = _strict_host_int(value, "`$name` in $path")
    result > 0 || throw(ArgumentError("`$name` must be positive in $path"))
    return result
end

function _required_bool(object, name::AbstractString, path::AbstractString)
    value = _json_required(object, name, path)
    value isa Bool || throw(ArgumentError("`$name` must be a boolean in $path"))
    return value
end

function _required_zero_real(object, name::AbstractString, path::AbstractString)
    value = _json_required(object, name, path)
    value isa Real && !(value isa Bool) || throw(ArgumentError(
        "`$name` must be numeric in $path",
    ))
    isfinite(value) && iszero(value) || throw(ArgumentError(
        "`$name` must be finite and zero in $path",
    ))
    return value
end

function _required_positive_float32(
    object,
    name::AbstractString,
    path::AbstractString,
)
    value = _json_required(object, name, path)
    value isa Real && !(value isa Bool) || throw(ArgumentError(
        "`$name` must be numeric in $path",
    ))
    result = try
        Float32(value)
    catch error
        error isa Union{InexactError,OverflowError,DomainError,MethodError} ||
            rethrow()
        throw(ArgumentError(
            "`$name` is not representable as Float32 in $path",
        ))
    end
    isfinite(result) && result > 0 || throw(ArgumentError(
        "`$name` must be positive and finite at Float32 precision in $path",
    ))
    return result
end

"""
    load_hf_qwen3_config(path; max_seq_len=nothing, variant=nothing)

Parse and validate a HuggingFace Qwen3 dense `config.json`, returning the
version-stable `NamedTuple` accepted by `GPTModel(config)`. When `variant` is
provided, all architecture-defining fields must exactly match that frozen
official dense-family member. Without it, compatible custom dense configs
remain supported and `qwen3_variant` is `nothing`.
"""
function load_hf_qwen3_config(
    path::AbstractString;
    max_seq_len=nothing,
    variant=nothing,
)
    requested_max_seq_len = _qwen3_requested_max_seq_len(max_seq_len)
    requested_variant = _qwen3_requested_dense_variant(variant)
    config = _json_object(path)

    model_type = _json_required(config, "model_type", path)
    model_type == "qwen3" || throw(ArgumentError(
        "unsupported HuggingFace model_type $(repr(model_type)); expected `qwen3`",
    ))

    if haskey(config, "architectures")
        architectures = config["architectures"]
        architectures isa JSON3.Array || throw(ArgumentError(
            "`architectures` must be an array in $path",
        ))
        "Qwen3ForCausalLM" in architectures || throw(ArgumentError(
            "config does not declare `Qwen3ForCausalLM` in $path",
        ))
    end

    hidden_act = _json_required(config, "hidden_act", path)
    hidden_act == "silu" || throw(ArgumentError(
        "unsupported Qwen3 hidden_act $(repr(hidden_act)); expected `silu`",
    ))

    attention_bias = _required_bool(config, "attention_bias", path)
    attention_bias && throw(ArgumentError("Qwen3 attention bias is not supported"))

    _required_zero_real(config, "attention_dropout", path)

    use_sliding_window = haskey(config, "use_sliding_window") ?
        config["use_sliding_window"] : false
    use_sliding_window isa Bool || throw(ArgumentError(
        "`use_sliding_window` must be a boolean in $path",
    ))
    use_sliding_window && throw(ArgumentError("sliding-window attention is not supported"))
    if haskey(config, "sliding_window")
        sliding_window = config["sliding_window"]
        sliding_window === nothing || throw(ArgumentError(
            "sliding-window attention is not supported",
        ))
    end
    if haskey(config, "rope_scaling")
        config["rope_scaling"] === nothing || throw(ArgumentError(
            "RoPE scaling is not supported",
        ))
    end

    vocab_size = _required_int(config, "vocab_size", path)
    d_model = _required_int(config, "hidden_size", path)
    num_layers = _required_int(config, "num_hidden_layers", path)
    num_heads = _required_int(config, "num_attention_heads", path)
    num_kv_heads = _required_int(config, "num_key_value_heads", path)
    head_dim = _required_int(config, "head_dim", path)
    mlp_hidden_dim = _required_int(config, "intermediate_size", path)
    max_positions = _required_int(config, "max_position_embeddings", path)
    num_heads % num_kv_heads == 0 || throw(ArgumentError(
        "num_attention_heads must be divisible by num_key_value_heads",
    ))
    iseven(head_dim) || throw(ArgumentError("Qwen3 head_dim must be even for RoPE"))

    resolved_max_seq_len = requested_max_seq_len === nothing ?
        max_positions : requested_max_seq_len
    resolved_max_seq_len <= max_positions || throw(ArgumentError(
        "max_seq_len must be in 1:$max_positions; got $resolved_max_seq_len",
    ))

    rms_norm_eps = _required_positive_float32(config, "rms_norm_eps", path)
    rope_theta = _required_positive_float32(config, "rope_theta", path)
    tie_embeddings = _required_bool(config, "tie_word_embeddings", path)
    dense_spec = _qwen3_dense_spec(
        vocab_size,
        d_model,
        mlp_hidden_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_norm_eps,
        rope_theta,
        max_positions,
        tie_embeddings,
    )
    if requested_variant !== nothing
        dense_spec === requested_variant || throw(ArgumentError(
            "Qwen3 config in $path does not match requested variant " *
            "$(requested_variant.variant)",
        ))
    end

    return (;
        vocab_size,
        d_model,
        num_heads,
        num_kv_heads,
        num_layers,
        head_dim,
        mlp_hidden_dim,
        use_bias=false,
        is_causal=true,
        use_rope=true,
        use_qk_norm=true,
        qk_norm_epsilon=Float32(rms_norm_eps),
        max_seq_len=resolved_max_seq_len,
        rope_theta=Float32(rope_theta),
        rope_style=:rotate_half,
        norm_epsilon=Float32(rms_norm_eps),
        norm_type=:rmsnorm,
        mlp_type=:swiglu,
        tie_embeddings,
        source_max_seq_len=max_positions,
        qwen3_variant=dense_spec === nothing ? nothing : dense_spec.variant,
    )
end

"""
    load_hf_qwen3_moe_config(path; max_seq_len=nothing)

Parse a HuggingFace `qwen3_moe` configuration into the constructor contract
accepted by `GPTModel`. Chapter 24 supports the original Qwen3 MoE topology in
which every decoder layer is sparse (`decoder_sparse_step == 1` and no
`mlp_only_layers`). Unsupported hybrid dense/sparse schedules fail closed.
"""
function load_hf_qwen3_moe_config(
    path::AbstractString;
    max_seq_len=nothing,
)
    requested_max_seq_len = _qwen3_requested_max_seq_len(max_seq_len)
    config = _json_object(path)

    model_type = _json_required(config, "model_type", path)
    model_type == "qwen3_moe" || throw(ArgumentError(
        "unsupported HuggingFace model_type $(repr(model_type)); expected `qwen3_moe`",
    ))
    if haskey(config, "architectures")
        architectures = config["architectures"]
        architectures isa JSON3.Array || throw(ArgumentError(
            "`architectures` must be an array in $path",
        ))
        "Qwen3MoeForCausalLM" in architectures || throw(ArgumentError(
            "config does not declare `Qwen3MoeForCausalLM` in $path",
        ))
    end

    _json_required(config, "hidden_act", path) == "silu" || throw(ArgumentError(
        "Qwen3 MoE requires hidden_act=`silu`",
    ))
    _required_bool(config, "attention_bias", path) && throw(ArgumentError(
        "Qwen3 MoE attention bias is not supported",
    ))
    _required_zero_real(config, "attention_dropout", path)

    use_sliding_window = haskey(config, "use_sliding_window") ?
        config["use_sliding_window"] : false
    use_sliding_window isa Bool || throw(ArgumentError(
        "`use_sliding_window` must be a boolean in $path",
    ))
    use_sliding_window && throw(ArgumentError("sliding-window attention is not supported"))
    haskey(config, "sliding_window") && config["sliding_window"] !== nothing &&
        throw(ArgumentError("sliding-window attention is not supported"))
    haskey(config, "rope_scaling") && config["rope_scaling"] !== nothing &&
        throw(ArgumentError("RoPE scaling is not supported"))

    decoder_sparse_step = _required_int(config, "decoder_sparse_step", path)
    decoder_sparse_step == 1 || throw(ArgumentError(
        "only all-sparse Qwen3 MoE layers are supported",
    ))
    mlp_only_layers = _json_required(config, "mlp_only_layers", path)
    mlp_only_layers isa JSON3.Array || throw(ArgumentError(
        "`mlp_only_layers` must be an array in $path",
    ))
    isempty(mlp_only_layers) || throw(ArgumentError(
        "dense mlp_only_layers are not supported",
    ))

    vocab_size = _required_int(config, "vocab_size", path)
    d_model = _required_int(config, "hidden_size", path)
    num_layers = _required_int(config, "num_hidden_layers", path)
    num_heads = _required_int(config, "num_attention_heads", path)
    num_kv_heads = _required_int(config, "num_key_value_heads", path)
    head_dim = _required_int(config, "head_dim", path)
    dense_mlp_hidden_dim = _required_int(config, "intermediate_size", path)
    mlp_hidden_dim = _required_int(config, "moe_intermediate_size", path)
    num_experts = _required_int(config, "num_experts", path)
    experts_per_token = _required_int(config, "num_experts_per_tok", path)
    experts_per_token <= num_experts || throw(ArgumentError(
        "num_experts_per_tok must not exceed num_experts",
    ))
    normalize_routing = _required_bool(config, "norm_topk_prob", path)
    max_positions = _required_int(config, "max_position_embeddings", path)
    num_heads % num_kv_heads == 0 || throw(ArgumentError(
        "num_attention_heads must be divisible by num_key_value_heads",
    ))
    iseven(head_dim) || throw(ArgumentError("Qwen3 MoE head_dim must be even for RoPE"))

    resolved_max_seq_len = requested_max_seq_len === nothing ?
        max_positions : requested_max_seq_len
    resolved_max_seq_len <= max_positions || throw(ArgumentError(
        "max_seq_len must be in 1:$max_positions; got $resolved_max_seq_len",
    ))
    rms_norm_eps = _required_positive_float32(config, "rms_norm_eps", path)
    rope_theta = _required_positive_float32(config, "rope_theta", path)
    tie_embeddings = _required_bool(config, "tie_word_embeddings", path)

    return (;
        vocab_size,
        d_model,
        num_heads,
        num_kv_heads,
        num_layers,
        head_dim,
        mlp_hidden_dim,
        use_bias=false,
        is_causal=true,
        use_rope=true,
        use_qk_norm=true,
        qk_norm_epsilon=Float32(rms_norm_eps),
        max_seq_len=resolved_max_seq_len,
        rope_theta=Float32(rope_theta),
        rope_style=:rotate_half,
        norm_epsilon=Float32(rms_norm_eps),
        norm_type=:rmsnorm,
        mlp_type=:qwen3_moe,
        tie_embeddings,
        num_experts,
        experts_per_token,
        normalize_routing,
        dense_mlp_hidden_dim,
        source_max_seq_len=max_positions,
        qwen3_model_type=:moe,
    )
end

function _read_le_uint64(io)
    bytes = read(io, 8)
    length(bytes) == 8 || throw(ArgumentError("safetensors file is shorter than 8 bytes"))
    value = zero(UInt64)
    @inbounds for i in 1:8
        value |= UInt64(bytes[i]) << (8 * (i - 1))
    end
    return value
end

function _checked_element_count(shape::Vector{Int}, name::AbstractString)
    count = 1
    for dim in shape
        dim >= 0 || throw(ArgumentError("negative dimension in safetensors tensor `$name`"))
        count = try
            Base.Checked.checked_mul(count, dim)
        catch
            throw(ArgumentError("shape product overflows for safetensors tensor `$name`"))
        end
    end
    return count
end

function _semantic_array(values::AbstractVector, shape::Vector{Int})
    isempty(shape) && return reshape(values, ())
    length(shape) == 1 && return reshape(values, shape[1])
    stored = reshape(values, Tuple(reverse(shape)))
    return permutedims(stored, Tuple(reverse(1:length(shape))))
end

function _decode_safetensors_values(
    raw::AbstractVector{UInt8},
    dtype::String,
    shape::Vector{Int};
    target_dtype::Type=Float32,
)
    values = if target_dtype === Float32
        if dtype == "F32"
            decoded = reinterpret(Float32, raw)
            length(shape) > 1 ? decoded : copy(decoded)
        elseif dtype == "BF16"
            bits = reinterpret(UInt16, raw)
            [reinterpret(Float32, UInt32(value) << 16) for value in bits]
        else
            throw(ArgumentError("unsupported safetensors dtype `$dtype`"))
        end
    elseif target_dtype === BFloat16
        if dtype == "BF16"
            # Multidimensional tensors are copied by `_semantic_array` while
            # reversing safetensors' row-major shape. Keep a bit-exact view of
            # the read buffer until then instead of allocating an intermediate
            # linear array. Scalars/vectors still own their returned storage.
            decoded = reinterpret(BFloat16, reinterpret(UInt16, raw))
            length(shape) > 1 ? decoded : copy(decoded)
        elseif dtype == "F32"
            _bf16_storage(reinterpret(Float32, raw))
        else
            throw(ArgumentError("unsupported safetensors dtype `$dtype`"))
        end
    else
        throw(ArgumentError(
            "safetensors loading supports target_dtype Float32 or BFloat16",
        ))
    end
    return _semantic_array(values, shape)
end

function _decode_safetensors_values!(
    destination::AbstractArray,
    raw::AbstractVector{UInt8},
    dtype::String,
    shape::Vector{Int},
)
    eltype(destination) in (Float32, BFloat16) || throw(ArgumentError(
        "safetensors destination must contain Float32 or BFloat16 values",
    ))
    size(destination) == Tuple(shape) || throw(DimensionMismatch(
        "safetensors destination has shape $(size(destination)); " *
        "expected $(Tuple(shape))",
    ))
    source_values = if dtype == "F32"
        reinterpret(Float32, raw)
    elseif dtype == "BF16"
        reinterpret(BFloat16, reinterpret(UInt16, raw))
    else
        throw(ArgumentError("unsupported safetensors dtype `$dtype`"))
    end
    length(source_values) == length(destination) || throw(ArgumentError(
        "safetensors payload length does not match destination",
    ))
    source = if isempty(shape)
        reshape(source_values, ())
    elseif length(shape) == 1
        reshape(source_values, shape[1])
    else
        stored = reshape(source_values, Tuple(reverse(shape)))
        PermutedDimsArray(stored, Tuple(reverse(1:length(shape))))
    end
    if eltype(destination) === BFloat16 && dtype == "F32" && destination isa StridedArray
        destination .= _bf16_storage_cast(destination).(source)
    else
        copyto!(destination, source)
    end
    return destination
end

function _safetensors_entries(path::AbstractString; dtypes=_SAFETENSORS_DTYPES)
    file_bytes = filesize(path)
    file_bytes >= 8 || throw(ArgumentError("safetensors file is shorter than 8 bytes: $path"))

    return open(path, "r") do io
        header_length_u64 = _read_le_uint64(io)
        header_length_u64 <= UInt64(typemax(Int)) || throw(ArgumentError(
            "safetensors header length does not fit in Int: $path",
        ))
        header_length = Int(header_length_u64)
        2 <= header_length <= _SAFETENSORS_MAX_HEADER_BYTES || throw(ArgumentError(
            "invalid safetensors header length $header_length in $path",
        ))
        8 + header_length <= file_bytes || throw(ArgumentError(
            "safetensors header exceeds file size: $path",
        ))

        header_bytes = read(io, header_length)
        length(header_bytes) == header_length || throw(ArgumentError(
            "truncated safetensors header: $path",
        ))
        header = try
            JSON3.read(String(header_bytes))
        catch err
            throw(ArgumentError(
                "invalid safetensors JSON header in $path: $(sprint(showerror, err))",
            ))
        end
        header isa JSON3.Object || throw(ArgumentError(
            "safetensors header root must be an object: $path",
        ))

        entries = NamedTuple[]
        seen_names = Set{String}()
        for raw_name in keys(header)
            name = String(raw_name)
            name == "__metadata__" && continue
            name in seen_names && throw(ArgumentError(
                "duplicate safetensors tensor name `$name` in $path",
            ))
            push!(seen_names, name)
            info = header[raw_name]
            info isa JSON3.Object || throw(ArgumentError(
                "metadata for safetensors tensor `$name` must be an object",
            ))

            dtype_raw = _json_required(info, "dtype", path)
            dtype_raw isa AbstractString || throw(ArgumentError(
                "dtype for safetensors tensor `$name` must be a string",
            ))
            dtype = String(dtype_raw)
            haskey(dtypes, dtype) || throw(ArgumentError(
                "unsupported safetensors dtype `$dtype` for tensor `$name`",
            ))

            shape_raw = _json_required(info, "shape", path)
            shape_raw isa JSON3.Array || throw(ArgumentError(
                "shape for safetensors tensor `$name` must be an array",
            ))
            all(dim -> dim isa Integer, shape_raw) || throw(ArgumentError(
                "shape for safetensors tensor `$name` must contain integers",
            ))
            shape = Int[dim for dim in shape_raw]
            element_count = _checked_element_count(shape, name)

            offsets = _json_required(info, "data_offsets", path)
            offsets isa JSON3.Array && length(offsets) == 2 || throw(ArgumentError(
                "data_offsets for safetensors tensor `$name` must have length two",
            ))
            all(offset -> offset isa Integer, offsets) || throw(ArgumentError(
                "data_offsets for safetensors tensor `$name` must contain integers",
            ))
            data_start, data_stop = Int(offsets[1]), Int(offsets[2])
            0 <= data_start <= data_stop || throw(ArgumentError(
                "invalid data_offsets for safetensors tensor `$name`",
            ))
            expected_bytes = try
                Base.Checked.checked_mul(element_count, dtypes[dtype])
            catch
                throw(ArgumentError("byte length overflows for safetensors tensor `$name`"))
            end
            data_stop - data_start == expected_bytes || throw(ArgumentError(
                "byte length does not match dtype/shape for safetensors tensor `$name`",
            ))
            push!(entries, (; name, dtype, shape, data_start, data_stop))
        end

        data_bytes = file_bytes - 8 - header_length
        cursor = 0
        for entry in sort(entries; by=entry -> (entry.data_start, entry.data_stop))
            entry.data_start == cursor || throw(ArgumentError(
                "safetensors data offsets contain a gap or overlap before `$(entry.name)`",
            ))
            entry.data_stop <= data_bytes || throw(ArgumentError(
                "safetensors tensor `$(entry.name)` exceeds file size",
            ))
            cursor = entry.data_stop
        end
        cursor == data_bytes || throw(ArgumentError(
            "safetensors data section contains unindexed bytes: $path",
        ))
        return entries, 8 + header_length
    end
end

function _safetensors_target_dtype(value)
    value in (Float32, BFloat16) || throw(ArgumentError(
        "safetensors loading only supports target_dtype Float32 or BFloat16",
    ))
    return value
end

function _load_safetensors_file(
    path::AbstractString;
    target_dtype::Type=Float32,
)
    requested_target_dtype = _safetensors_target_dtype(target_dtype)
    isfile(path) || throw(ArgumentError("safetensors file does not exist: $path"))
    entries, data_base = _safetensors_entries(path)
    tensors = Dict{String,Any}()

    open(path, "r") do io
        for entry in entries
            seek(io, data_base + entry.data_start)
            raw = read(io, entry.data_stop - entry.data_start)
            length(raw) == entry.data_stop - entry.data_start || throw(ArgumentError(
                "truncated data for safetensors tensor `$(entry.name)`",
            ))
            tensors[entry.name] = _decode_safetensors_values(
                raw,
                entry.dtype,
                entry.shape;
                target_dtype=requested_target_dtype,
            )
        end
    end
    return tensors
end

function _safe_shard_path(root::AbstractString, shard::AbstractString)
    isabspath(shard) && throw(ArgumentError("safetensors shard path must be relative"))
    path = normpath(joinpath(root, shard))
    relative = relpath(path, root)
    (relative == ".." || startswith(relative, "..$(Base.Filesystem.path_separator)")) &&
        throw(ArgumentError("safetensors shard path escapes the model directory"))
    return path
end

function _load_safetensors_index(
    path::AbstractString;
    target_dtype::Type=Float32,
)
    requested_target_dtype = _safetensors_target_dtype(target_dtype)
    index = _json_object(path)
    weight_map_raw = _json_required(index, "weight_map", path)
    weight_map_raw isa JSON3.Object || throw(ArgumentError(
        "safetensors index `weight_map` must be an object: $path",
    ))
    weight_map = Dict{String,String}()
    for raw_name in keys(weight_map_raw)
        name = String(raw_name)
        haskey(weight_map, name) && throw(ArgumentError(
            "duplicate tensor `$name` in safetensors index",
        ))
        shard_raw = weight_map_raw[raw_name]
        shard_raw isa AbstractString || throw(ArgumentError(
            "safetensors shard name for `$name` must be a string",
        ))
        weight_map[name] = String(shard_raw)
    end
    isempty(weight_map) && throw(ArgumentError("safetensors index weight_map is empty"))

    root = dirname(abspath(path))
    merged = Dict{String,Any}()
    for shard in sort!(unique!(collect(values(weight_map))))
        shard_path = _safe_shard_path(root, shard)
        shard_tensors = _load_safetensors_file(
            shard_path;
            target_dtype=requested_target_dtype,
        )
        for (name, tensor) in shard_tensors
            get(weight_map, name, nothing) == shard || throw(ArgumentError(
                "tensor `$name` is stored in `$shard` but the index assigns a different shard",
            ))
            haskey(merged, name) && throw(ArgumentError(
                "duplicate tensor `$name` across safetensors shards",
            ))
            merged[name] = tensor
        end
    end
    Set(keys(merged)) == Set(keys(weight_map)) || throw(ArgumentError(
        "safetensors index contains missing or unindexed tensors",
    ))
    return merged
end

"""
    load_safetensors(path; target_dtype=Float32)

Strictly load BF16/F32 tensors from one `.safetensors` file, a
`model.safetensors.index.json`, or a model directory containing either form.
Arrays are returned with their declared semantic shape in a string-keyed Dict.
"""
function load_safetensors(
    path::AbstractString;
    target_dtype::Type=Float32,
)
    requested_target_dtype = _safetensors_target_dtype(target_dtype)
    resolved = if isdir(path)
        single = joinpath(path, "model.safetensors")
        index = joinpath(path, "model.safetensors.index.json")
        if isfile(single)
            single
        elseif isfile(index)
            index
        else
            throw(ArgumentError(
                "model directory contains neither model.safetensors nor model.safetensors.index.json: $path",
            ))
        end
    else
        path
    end

    endswith(resolved, ".index.json") && return _load_safetensors_index(
        resolved;
        target_dtype=requested_target_dtype,
    )
    return _load_safetensors_file(
        resolved;
        target_dtype=requested_target_dtype,
    )
end

function _expect_tensor(
    tensors::AbstractDict,
    name::String,
    expected_shape::Tuple,
)
    haskey(tensors, name) || throw(ArgumentError("missing HuggingFace tensor `$name`"))
    tensor = tensors[name]
    tensor isa AbstractArray || throw(ArgumentError(
        "HuggingFace tensor `$name` is not an array",
    ))
    return _expect_tensor(tensor, name, expected_shape)
end

function _expect_tensor(
    tensor::AbstractArray,
    name::String,
    expected_shape::Tuple,
)
    size(tensor) == expected_shape || throw(DimensionMismatch(
        "HuggingFace tensor `$name` has shape $(size(tensor)); expected $expected_shape",
    ))
    eltype(tensor) in (Float32, BFloat16) || throw(ArgumentError(
        "HuggingFace tensor `$name` must contain Float32 or BFloat16 values after loading",
    ))
    return tensor
end

function _qwen3_expected_tensor_names(model::GPTModel)
    names = Set(["model.embed_tokens.weight", "model.norm.weight"])
    for layer in 0:(model.num_layers - 1)
        prefix = "model.layers.$layer"
        union!(names, [
            "$prefix.input_layernorm.weight",
            "$prefix.self_attn.q_proj.weight",
            "$prefix.self_attn.k_proj.weight",
            "$prefix.self_attn.v_proj.weight",
            "$prefix.self_attn.o_proj.weight",
            "$prefix.self_attn.q_norm.weight",
            "$prefix.self_attn.k_norm.weight",
            "$prefix.post_attention_layernorm.weight",
            "$prefix.mlp.gate_proj.weight",
            "$prefix.mlp.up_proj.weight",
            "$prefix.mlp.down_proj.weight",
        ])
    end
    model.tie_embeddings || push!(names, "lm_head.weight")
    return names
end

function _format_tensor_names(names)
    values = sort!(collect(names))
    length(values) <= 8 && return join(values, ", ")
    return join(values[1:8], ", ") * ", … ($(length(values)) total)"
end

"""
    _qwen3_block_parameters(model, tensors, layer)

Map one HuggingFace Qwen3 decoder layer (0-based `layer`) into the Lux block
parameter tree. `tensors` only needs `haskey` and `getindex`, so the same
mapping serves the in-memory state dict and the streamed reader.
"""
function _qwen3_block_parameters(
    model::GPTModel,
    tensors::AbstractDict,
    layer::Int,
)
    d_model = model.d_model
    q_dim = model.num_heads * model.head_dim
    kv_dim = model.num_kv_heads * model.head_dim
    hidden_dim = model.mlp_hidden_dim
    prefix = "model.layers.$layer"
    norm1 = (; scale=reshape(_expect_tensor(
        tensors,
        "$prefix.input_layernorm.weight",
        (d_model,),
    ), d_model, 1, 1))
    attn = (;
        q_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.q_proj.weight",
            (q_dim, d_model),
        )),
        k_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.k_proj.weight",
            (kv_dim, d_model),
        )),
        v_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.v_proj.weight",
            (kv_dim, d_model),
        )),
        o_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.o_proj.weight",
            (d_model, q_dim),
        )),
        q_norm=(; scale=_expect_tensor(
            tensors,
            "$prefix.self_attn.q_norm.weight",
            (model.head_dim,),
        )),
        k_norm=(; scale=_expect_tensor(
            tensors,
            "$prefix.self_attn.k_norm.weight",
            (model.head_dim,),
        )),
    )
    norm2 = (; scale=reshape(_expect_tensor(
        tensors,
        "$prefix.post_attention_layernorm.weight",
        (d_model,),
    ), d_model, 1, 1))
    mlp = (;
        gate_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.mlp.gate_proj.weight",
            (hidden_dim, d_model),
        )),
        up_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.mlp.up_proj.weight",
            (hidden_dim, d_model),
        )),
        down_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.mlp.down_proj.weight",
            (d_model, hidden_dim),
        )),
    )
    return (; norm1, attn, norm2, mlp)
end

function _qwen3_moe_expected_tensor_names(model::GPTModel)
    names = Set(["model.embed_tokens.weight", "model.norm.weight"])
    for layer in 0:(model.num_layers - 1)
        prefix = "model.layers.$layer"
        union!(names, [
            "$prefix.input_layernorm.weight",
            "$prefix.self_attn.q_proj.weight",
            "$prefix.self_attn.k_proj.weight",
            "$prefix.self_attn.v_proj.weight",
            "$prefix.self_attn.o_proj.weight",
            "$prefix.self_attn.q_norm.weight",
            "$prefix.self_attn.k_norm.weight",
            "$prefix.post_attention_layernorm.weight",
            "$prefix.mlp.gate.weight",
        ])
        for expert in 0:(model.num_experts - 1)
            expert_prefix = "$prefix.mlp.experts.$expert"
            union!(names, [
                "$expert_prefix.gate_proj.weight",
                "$expert_prefix.up_proj.weight",
                "$expert_prefix.down_proj.weight",
            ])
        end
    end
    model.tie_embeddings || push!(names, "lm_head.weight")
    return names
end

function _qwen3_validate_moe_semantics(model::GPTModel)
    model.norm_type === :rmsnorm || throw(ArgumentError("Qwen3 MoE requires RMSNorm"))
    model.mlp_type === :qwen3_moe || throw(ArgumentError(
        "Qwen3 MoE loading requires mlp_type=:qwen3_moe",
    ))
    model.use_qk_norm || throw(ArgumentError("Qwen3 MoE requires QK-Norm"))
    model.use_rope && model.rope_style === :rotate_half || throw(ArgumentError(
        "Qwen3 MoE requires rotate_half RoPE",
    ))
    model.use_bias && throw(ArgumentError(
        "Qwen3 MoE loading requires bias-free projections",
    ))
    model.lm_head_bias && throw(ArgumentError(
        "Qwen3 MoE loading requires a bias-free LM head",
    ))
    return nothing
end

function _qwen3_validate_moe_tensor_names(
    model::GPTModel,
    actual_names::Set{String},
)
    expected_names = _qwen3_moe_expected_tensor_names(model)
    allowed_names = model.tie_embeddings ?
        union(expected_names, Set(["lm_head.weight"])) : expected_names
    missing = setdiff(expected_names, actual_names)
    unexpected = setdiff(actual_names, allowed_names)
    isempty(missing) || throw(ArgumentError(
        "missing HuggingFace tensors: $(_format_tensor_names(missing))",
    ))
    isempty(unexpected) || throw(ArgumentError(
        "unexpected HuggingFace tensors: $(_format_tensor_names(unexpected))",
    ))
    return nothing
end

_qwen3_moe_sha256_file(path::AbstractString) = open(path, "r") do io
    bytes2hex(sha256(io))
end

function _qwen3_moe_config_matches(config, spec::Qwen3MoECheckpointSpec)
    return config.vocab_size == spec.vocab_size &&
        config.d_model == spec.d_model &&
        config.dense_mlp_hidden_dim == spec.dense_mlp_hidden_dim &&
        config.mlp_hidden_dim == spec.moe_hidden_dim &&
        config.num_layers == spec.num_layers &&
        config.num_heads == spec.num_heads &&
        config.num_kv_heads == spec.num_kv_heads &&
        config.head_dim == spec.head_dim &&
        config.num_experts == spec.num_experts &&
        config.experts_per_token == spec.experts_per_token &&
        config.source_max_seq_len == spec.max_position_embeddings &&
        config.normalize_routing &&
        !config.tie_embeddings
end

function _qwen3_moe_index_tensor_count(spec::Qwen3MoECheckpointSpec)
    per_layer = BigInt(9) + 3 * BigInt(spec.num_experts)
    return _qwen3_parameter_count_int(
        BigInt(3) + BigInt(spec.num_layers) * per_layer,
        "Qwen3 MoE index tensor count",
    )
end

"""
    verify_qwen3_moe_checkpoint(
        model_dir;
        spec=qwen3_moe_checkpoint_spec(),
        verify_shard_checksums=true,
    )

Verify a local `Qwen/Qwen3-30B-A3B` directory against its frozen immutable
revision. Config and index SHA256 are always checked, followed by the exact
18,867-tensor name set, 16-shard assignment set, tensor byte count, and shard
file sizes. Full 61 GB shard hashing can be skipped for a fast structural
preflight by setting `verify_shard_checksums=false`; the returned report makes
that weaker mode explicit.
"""
function verify_qwen3_moe_checkpoint(
    model_dir::AbstractString;
    spec::Qwen3MoECheckpointSpec=qwen3_moe_checkpoint_spec(),
    verify_shard_checksums::Bool=true,
)
    isdir(model_dir) || throw(ArgumentError(
        "model directory does not exist: $model_dir",
    ))
    expected_index_tensor_count = _qwen3_moe_index_tensor_count(spec)
    expected_index_tensor_count == spec.index_tensor_count || throw(ArgumentError(
        "frozen Qwen3 MoE architecture does not match index tensor count",
    ))
    expected_tensor_bytes = _qwen3_parameter_count_int(
        2 * BigInt(qwen3_moe_parameter_count(spec)),
        "Qwen3 MoE BF16 tensor byte count",
    )
    expected_tensor_bytes == spec.tensor_bytes || throw(ArgumentError(
        "frozen Qwen3 MoE parameter count does not match BF16 tensor bytes",
    ))
    expected_shard_payload_bytes = _qwen3_parameter_count_int(
        sum(
            (BigInt(shard.bytes) for shard in spec.shards);
            init=BigInt(0),
        ),
        "Qwen3 MoE shard payload byte count",
    )
    expected_shard_payload_bytes == spec.shard_payload_bytes || throw(ArgumentError(
        "frozen Qwen3 MoE shard sizes do not match payload byte total",
    ))
    config_path = joinpath(model_dir, "config.json")
    index_path = joinpath(model_dir, "model.safetensors.index.json")
    isfile(config_path) || throw(ArgumentError(
        "required Qwen3 MoE config does not exist: $config_path",
    ))
    isfile(index_path) || throw(ArgumentError(
        "required Qwen3 MoE index does not exist: $index_path",
    ))

    config_sha256 = _qwen3_moe_sha256_file(config_path)
    config_sha256 == spec.config_sha256 || throw(ArgumentError(
        "Qwen3 MoE config checksum mismatch: expected " *
        "$(spec.config_sha256), computed $config_sha256",
    ))
    config = load_hf_qwen3_moe_config(
        config_path;
        max_seq_len=spec.max_position_embeddings,
    )
    _qwen3_moe_config_matches(config, spec) || throw(ArgumentError(
        "config does not match the frozen $(spec.variant) architecture",
    ))
    model = GPTModel(config)

    index_sha256 = _qwen3_moe_sha256_file(index_path)
    index_sha256 == spec.index_sha256 || throw(ArgumentError(
        "Qwen3 MoE index checksum mismatch: expected $(spec.index_sha256), " *
        "computed $index_sha256",
    ))
    index = _json_object(index_path)
    metadata = _json_required(index, "metadata", index_path)
    metadata isa JSON3.Object || throw(ArgumentError(
        "safetensors index `metadata` must be an object: $index_path",
    ))
    raw_total_size = _json_required(metadata, "total_size", index_path)
    total_size = _strict_host_int(
        raw_total_size,
        "Qwen3 MoE index metadata.total_size",
    )
    total_size >= 0 || throw(ArgumentError(
        "Qwen3 MoE index metadata.total_size must be non-negative",
    ))
    total_size == spec.tensor_bytes || throw(ArgumentError(
        "Qwen3 MoE index tensor byte count does not match frozen contract",
    ))
    weight_map = _json_required(index, "weight_map", index_path)
    weight_map isa JSON3.Object || throw(ArgumentError(
        "safetensors index `weight_map` must be an object: $index_path",
    ))
    length(weight_map) == spec.index_tensor_count || throw(ArgumentError(
        "Qwen3 MoE index has $(length(weight_map)) tensors; expected " *
        "$(spec.index_tensor_count)",
    ))
    actual_names = Set(String.(collect(keys(weight_map))))
    _qwen3_validate_moe_tensor_names(model, actual_names)

    expected_shards = Set(shard.filename for shard in spec.shards)
    assigned_shards = Set{String}()
    for raw_name in keys(weight_map)
        shard = weight_map[raw_name]
        shard isa AbstractString || throw(ArgumentError(
            "safetensors shard assignment must be a string for $(String(raw_name))",
        ))
        push!(assigned_shards, String(shard))
    end
    assigned_shards == expected_shards || throw(ArgumentError(
        "Qwen3 MoE index shard set does not match frozen contract",
    ))

    verified_shards = NamedTuple[]
    for shard in spec.shards
        path = joinpath(model_dir, shard.filename)
        isfile(path) || throw(ArgumentError(
            "required Qwen3 MoE shard does not exist: $path",
        ))
        actual_bytes = filesize(path)
        actual_bytes == shard.bytes || throw(ArgumentError(
            "Qwen3 MoE shard size mismatch for $(shard.filename): expected " *
            "$(shard.bytes), found $actual_bytes",
        ))
        actual_sha256 = verify_shard_checksums ?
            _qwen3_moe_sha256_file(path) : nothing
        if verify_shard_checksums && actual_sha256 != shard.sha256
            throw(ArgumentError(
                "Qwen3 MoE shard checksum mismatch for $(shard.filename): " *
                "expected $(shard.sha256), computed $actual_sha256",
            ))
        end
        push!(verified_shards, (;
            path=shard.filename,
            bytes=actual_bytes,
            sha256=actual_sha256,
        ))
    end
    return (;
        spec,
        source=abspath(model_dir),
        config,
        config_sha256,
        index_sha256,
        tensor_count=length(weight_map),
        tensor_bytes=total_size,
        shard_payload_bytes=expected_shard_payload_bytes,
        shard_checksums_verified=verify_shard_checksums,
        shards=Tuple(verified_shards),
    )
end

function _qwen3_moe_block_parameters(
    model::GPTModel,
    tensors::AbstractDict,
    layer::Int,
)
    d_model = model.d_model
    q_dim = model.num_heads * model.head_dim
    kv_dim = model.num_kv_heads * model.head_dim
    hidden_dim = model.mlp_hidden_dim
    prefix = "model.layers.$layer"

    norm1 = (; scale=reshape(_expect_tensor(
        tensors,
        "$prefix.input_layernorm.weight",
        (d_model,),
    ), d_model, 1, 1))
    attn = (;
        q_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.q_proj.weight",
            (q_dim, d_model),
        )),
        k_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.k_proj.weight",
            (kv_dim, d_model),
        )),
        v_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.v_proj.weight",
            (kv_dim, d_model),
        )),
        o_proj=(; weight=_expect_tensor(
            tensors,
            "$prefix.self_attn.o_proj.weight",
            (d_model, q_dim),
        )),
        q_norm=(; scale=_expect_tensor(
            tensors,
            "$prefix.self_attn.q_norm.weight",
            (model.head_dim,),
        )),
        k_norm=(; scale=_expect_tensor(
            tensors,
            "$prefix.self_attn.k_norm.weight",
            (model.head_dim,),
        )),
    )
    norm2 = (; scale=reshape(_expect_tensor(
        tensors,
        "$prefix.post_attention_layernorm.weight",
        (d_model,),
    ), d_model, 1, 1))

    gate = (; weight=_expect_tensor(
        tensors,
        "$prefix.mlp.gate.weight",
        (model.num_experts, d_model),
    ))
    gate_values = Vector{Any}(undef, model.num_experts)
    up_values = Vector{Any}(undef, model.num_experts)
    down_values = Vector{Any}(undef, model.num_experts)
    for expert in 0:(model.num_experts - 1)
        expert_prefix = "$prefix.mlp.experts.$expert"
        gate_values[expert + 1] = reshape(_expect_tensor(
            tensors,
            "$expert_prefix.gate_proj.weight",
            (hidden_dim, d_model),
        ), hidden_dim, d_model, 1)
        up_values[expert + 1] = reshape(_expect_tensor(
            tensors,
            "$expert_prefix.up_proj.weight",
            (hidden_dim, d_model),
        ), hidden_dim, d_model, 1)
        down_values[expert + 1] = reshape(_expect_tensor(
            tensors,
            "$expert_prefix.down_proj.weight",
            (d_model, hidden_dim),
        ), d_model, hidden_dim, 1)
    end
    experts = (;
        gate_proj=cat(gate_values...; dims=3),
        up_proj=cat(up_values...; dims=3),
        down_proj=cat(down_values...; dims=3),
    )
    mlp = (; gate, experts)
    return (; norm1, attn, norm2, mlp)
end

"""
    load_hf_qwen3_parameters(model, tensors)

Map a complete, Float32 HuggingFace Qwen3 state dict into the Lux parameter
tree. Missing and unexpected tensors are rejected before any tree is returned.
"""
function _qwen3_validate_semantics(model::GPTModel)
    model.norm_type === :rmsnorm || throw(ArgumentError("Qwen3 requires RMSNorm"))
    model.mlp_type === :swiglu || throw(ArgumentError("Qwen3 requires SwiGLU"))
    model.use_qk_norm || throw(ArgumentError("Qwen3 requires QK-Norm"))
    model.use_rope && model.rope_style === :rotate_half || throw(ArgumentError(
        "Qwen3 requires rotate_half RoPE",
    ))
    model.use_bias && throw(ArgumentError(
        "Qwen3 weight loading requires bias-free projections",
    ))
    model.lm_head_bias && throw(ArgumentError(
        "Qwen3 weight loading requires a bias-free LM head",
    ))
    return nothing
end

function _qwen3_validate_tensor_names(model::GPTModel, actual_names::Set{String})
    expected_names = _qwen3_expected_tensor_names(model)
    allowed_names = model.tie_embeddings ?
        union(expected_names, Set(["lm_head.weight"])) : expected_names
    missing = setdiff(expected_names, actual_names)
    unexpected = setdiff(actual_names, allowed_names)
    isempty(missing) || throw(ArgumentError(
        "missing HuggingFace tensors: $(_format_tensor_names(missing))",
    ))
    isempty(unexpected) || throw(ArgumentError(
        "unexpected HuggingFace tensors: $(_format_tensor_names(unexpected))",
    ))
    return nothing
end

function load_hf_qwen3_parameters(
    model::GPTModel,
    tensors::AbstractDict,
)
    _qwen3_validate_semantics(model)
    _qwen3_validate_tensor_names(model, Set(String.(collect(keys(tensors)))))

    d_model = model.d_model

    embedding_hf = _expect_tensor(
        tensors,
        "model.embed_tokens.weight",
        (model.vocab_size, d_model),
    )
    if model.tie_embeddings && haskey(tensors, "lm_head.weight")
        tied_head = _expect_tensor(
            tensors,
            "lm_head.weight",
            (model.vocab_size, d_model),
        )
        tied_head == embedding_hf || throw(ArgumentError(
            "tied Qwen3 lm_head.weight does not equal model.embed_tokens.weight",
        ))
    end
    token_embedding = (; weight=permutedims(embedding_hf, (2, 1)))

    block_values = ntuple(model.num_layers) do julia_layer
        return _qwen3_block_parameters(model, tensors, julia_layer - 1)
    end
    block_names = Tuple(Symbol("layer_$layer") for layer in 1:model.num_layers)
    blocks = NamedTuple{block_names}(block_values)

    final_norm = (; scale=reshape(_expect_tensor(
        tensors,
        "model.norm.weight",
        (d_model,),
    ), d_model, 1, 1))
    lm_head = if model.tie_embeddings
        (;)
    else
        (; weight=_expect_tensor(
            tensors,
            "lm_head.weight",
            (model.vocab_size, d_model),
        ))
    end
    return (; token_embedding, blocks, final_norm, lm_head)
end

"""
    load_hf_qwen3_moe_parameters(model, tensors)

Strictly map an original-format HuggingFace Qwen3 MoE state dict. Expert
matrices named `mlp.experts.N.{gate,up,down}_proj.weight` are stacked along a
third expert dimension in the LifeAI parameter tree.
"""
function load_hf_qwen3_moe_parameters(
    model::GPTModel,
    tensors::AbstractDict,
)
    _qwen3_validate_moe_semantics(model)
    actual_names = Set(String.(collect(keys(tensors))))
    _qwen3_validate_moe_tensor_names(model, actual_names)

    d_model = model.d_model
    embedding_hf = _expect_tensor(
        tensors,
        "model.embed_tokens.weight",
        (model.vocab_size, d_model),
    )
    if model.tie_embeddings && haskey(tensors, "lm_head.weight")
        tied_head = _expect_tensor(
            tensors,
            "lm_head.weight",
            (model.vocab_size, d_model),
        )
        tied_head == embedding_hf || throw(ArgumentError(
            "tied Qwen3 MoE lm_head.weight does not equal model.embed_tokens.weight",
        ))
    end
    token_embedding = (; weight=permutedims(embedding_hf, (2, 1)))

    block_values = ntuple(model.num_layers) do julia_layer
        _qwen3_moe_block_parameters(model, tensors, julia_layer - 1)
    end
    block_names = Tuple(Symbol("layer_$layer") for layer in 1:model.num_layers)
    blocks = NamedTuple{block_names}(block_values)
    final_norm = (; scale=reshape(_expect_tensor(
        tensors,
        "model.norm.weight",
        (d_model,),
    ), d_model, 1, 1))
    lm_head = model.tie_embeddings ? (;) : (; weight=_expect_tensor(
        tensors,
        "lm_head.weight",
        (model.vocab_size, d_model),
    ))
    return (; token_embedding, blocks, final_norm, lm_head)
end

"""
    hf_token_ids(ids; vocab_size=nothing)

Convert HuggingFace's 0-based token ids to LifeAI's public 1-based token ids.
The array shape is preserved.
"""
function hf_token_ids(ids::AbstractArray{T}; vocab_size=nothing) where {T<:Integer}
    values = _strict_host_int_array(ids, "HuggingFace token id")
    all(id -> id >= 0, values) || throw(ArgumentError(
        "HuggingFace token ids must be non-negative",
    ))
    all(id -> id < typemax(Int), values) || throw(ArgumentError(
        "HuggingFace token id cannot be incremented within the host integer range",
    ))
    if vocab_size !== nothing
        resolved_vocab_size = _strict_host_int(vocab_size, "vocab_size")
        resolved_vocab_size > 0 || throw(ArgumentError("vocab_size must be positive"))
        all(id -> id < resolved_vocab_size, values) || throw(ArgumentError(
            "HuggingFace token id is outside 0:$(resolved_vocab_size - 1)",
        ))
    end
    return values .+ 1
end

"""
    load_hf_qwen3_model(
        model_dir;
        max_seq_len=2048,
        weight_dtype=Float32,
        variant=nothing,
    )

Load a local HuggingFace Qwen3 dense model directory into a `GPTModel`, Lux
parameter tree, and Lux state tree. This function never downloads files.
Pass `variant` to require an exact official dense-family shape.
`weight_dtype=BFloat16` keeps BF16 storage bits untouched and halves resident
parameter memory; the resulting tree is consumed by `hf_qwen3_bf16_forward`
(the Float32 forward paths expect `weight_dtype=Float32`).
"""
function load_hf_qwen3_model(
    model_dir::AbstractString;
    max_seq_len=2048,
    weight_dtype::Type=Float32,
    variant=nothing,
)
    requested_max_seq_len = _qwen3_requested_max_seq_len(max_seq_len)
    requested_variant = _qwen3_requested_dense_variant(variant)
    requested_weight_dtype = _qwen3_weight_dtype(weight_dtype)
    isdir(model_dir) || throw(ArgumentError("model directory does not exist: $model_dir"))
    config = load_hf_qwen3_config(
        joinpath(model_dir, "config.json");
        max_seq_len=requested_max_seq_len,
        variant=requested_variant === nothing ?
            nothing : requested_variant.variant,
    )
    model = GPTModel(config)
    tensors = load_safetensors(model_dir; target_dtype=requested_weight_dtype)
    parameters = load_hf_qwen3_parameters(model, tensors)
    # Parameters reuse every linear/norm array, while the tied HF checkpoint may
    # also contain two large source matrices that were validated and copied into
    # the LifeAI embedding layout. Drop the state-dict container before states
    # are constructed so those source-only arrays can be reclaimed.
    empty!(tensors)
    GC.gc(false)
    states = Lux.initialstates(Xoshiro(0), model)
    dense_spec = config.qwen3_variant === nothing ?
        nothing : qwen3_dense_spec(config.qwen3_variant)
    return (;
        model,
        parameters,
        states,
        config,
        variant=dense_spec,
        source=abspath(model_dir),
    )
end

"""
    load_hf_qwen3_moe_model(model_dir; max_seq_len=2048, weight_dtype=Float32)

Load an original-format local HuggingFace Qwen3 MoE checkpoint. This initial
Chapter 24 path is an in-memory correctness loader intended for tiny fixtures
and architecture parity; production-size expert streaming is a separate close
condition because the official checkpoints cannot fit in the dense loader's
host-memory envelope.
"""
function load_hf_qwen3_moe_model(
    model_dir::AbstractString;
    max_seq_len=2048,
    weight_dtype::Type=Float32,
)
    requested_max_seq_len = _qwen3_requested_max_seq_len(max_seq_len)
    requested_weight_dtype = _qwen3_weight_dtype(weight_dtype)
    isdir(model_dir) || throw(ArgumentError("model directory does not exist: $model_dir"))
    config = load_hf_qwen3_moe_config(
        joinpath(model_dir, "config.json");
        max_seq_len=requested_max_seq_len,
    )
    model = GPTModel(config)
    tensors = load_safetensors(model_dir; target_dtype=requested_weight_dtype)
    parameters = load_hf_qwen3_moe_parameters(model, tensors)
    empty!(tensors)
    GC.gc(false)
    states = Lux.initialstates(Xoshiro(0), model)
    return (;
        model,
        parameters,
        states,
        config,
        source=abspath(model_dir),
    )
end

"""
    load_hf_qwen3_bundle(
        model_dir;
        max_seq_len=2048,
        revision="",
        variant=nothing,
        ...,
    )

Load a local Qwen3 model and its exact HuggingFace tokenizer files as one
text-generation bundle. The tokenizer may define fewer ids than the padded
embedding vocabulary, but every defined tokenizer id must fit the model.
"""
function load_hf_qwen3_bundle(
    model_dir::AbstractString;
    max_seq_len=2048,
    weight_dtype::Type=Float32,
    revision::AbstractString="",
    variant=nothing,
)
    requested_max_seq_len = _qwen3_requested_max_seq_len(max_seq_len)
    requested_variant = _qwen3_requested_dense_variant(variant)
    requested_weight_dtype = _qwen3_weight_dtype(weight_dtype)
    tokenizer = load_hf_qwen3_tokenizer(model_dir; revision)
    loaded = load_hf_qwen3_model(
        model_dir;
        max_seq_len=requested_max_seq_len,
        weight_dtype=requested_weight_dtype,
        variant=requested_variant === nothing ?
            nothing : requested_variant.variant,
    )
    vocab_size(tokenizer) <= loaded.model.vocab_size || throw(ArgumentError(
        "tokenizer vocabulary exceeds the Qwen3 model embedding vocabulary",
    ))
    generation_config = hf_generation_config(tokenizer)
    return merge(loaded, (; tokenizer, generation_config))
end

"""
    hf_qwen3_forward_trace(model, tokens, ps, st)

Run an eager Qwen3 forward pass while returning the embedding output, every
block residual output, final normalized hidden state, and logits. Intended for
offline HuggingFace parity fixtures.
"""
function hf_qwen3_forward_trace(
    model::GPTModel,
    tokens,
    ps,
    st::NamedTuple,
)
    @assert ndims(tokens) == 2 "`tokens` must have shape (seq_len, batch)"
    _validate_token_ids(tokens, model.vocab_size)
    x, st_embedding = model.token_embedding(
        tokens,
        ps.token_embedding,
        st.token_embedding,
    )
    x = _add_position_embedding(model, x, ps, 1)
    embedding = x
    block_outputs = Any[]
    state_values = Any[]
    block_names = keys(model.blocks.layers)
    for name in block_names
        block = getproperty(model.blocks.layers, name)
        x, st_block = block(
            x,
            getproperty(ps.blocks, name),
            getproperty(st.blocks, name),
        )
        push!(block_outputs, x)
        push!(state_values, st_block)
    end
    st_blocks = NamedTuple{Tuple(block_names)}(Tuple(state_values))
    final_hidden, st_final = model.final_norm(x, ps.final_norm, st.final_norm)
    logits, st_lm = _project_logits(model, final_hidden, ps, st.lm_head)
    states = (;
        token_embedding=st_embedding,
        blocks=st_blocks,
        final_norm=st_final,
        lm_head=st_lm,
    )
    return (;
        embedding,
        blocks=Tuple(block_outputs),
        final_hidden,
        logits,
        states,
    )
end

"""
    hf_qwen3_moe_forward_trace(model, tokens, ps, st)

Run the eager Qwen3 MoE path while exposing each router's pre-top-k logits in
addition to the standard embedding/block/final/logit trace. This mirrors the
decoder block explicitly so the routing input is observed at the same point as
HuggingFace: after the post-attention RMSNorm and before expert dispatch.
"""
function hf_qwen3_moe_forward_trace(
    model::GPTModel,
    tokens,
    ps,
    st::NamedTuple,
)
    model.mlp_type === :qwen3_moe || throw(ArgumentError(
        "MoE tracing requires mlp_type=:qwen3_moe",
    ))
    ndims(tokens) == 2 || throw(DimensionMismatch(
        "`tokens` must have shape (seq_len, batch)",
    ))
    _validate_token_ids(tokens, model.vocab_size)

    x, st_embedding = model.token_embedding(
        tokens,
        ps.token_embedding,
        st.token_embedding,
    )
    x = _add_position_embedding(model, x, ps, 1)
    embedding = x
    block_outputs = Any[]
    router_outputs = Any[]
    state_values = Any[]
    block_names = keys(model.blocks.layers)

    for name in block_names
        block = getproperty(model.blocks.layers, name)
        block_ps = getproperty(ps.blocks, name)
        block_st = getproperty(st.blocks, name)

        x_norm1, st_norm1 = block.norm1(x, block_ps.norm1, block_st.norm1)
        attn_out, st_attn = block.attn(x_norm1, block_ps.attn, block_st.attn)
        residual = x .+ attn_out
        x_norm2, st_norm2 = block.norm2(
            residual,
            block_ps.norm2,
            block_st.norm2,
        )
        router_logits = block_ps.mlp.gate.weight * reshape(x_norm2, model.d_model, :)
        mlp_out, st_mlp = block.mlp(x_norm2, block_ps.mlp, block_st.mlp)
        x = residual .+ mlp_out

        push!(router_outputs, router_logits)
        push!(block_outputs, x)
        push!(state_values, (;
            norm1=st_norm1,
            attn=st_attn,
            norm2=st_norm2,
            mlp=st_mlp,
        ))
    end

    st_blocks = NamedTuple{Tuple(block_names)}(Tuple(state_values))
    final_hidden, st_final = model.final_norm(x, ps.final_norm, st.final_norm)
    logits, st_lm = _project_logits(model, final_hidden, ps, st.lm_head)
    states = (;
        token_embedding=st_embedding,
        blocks=st_blocks,
        final_norm=st_final,
        lm_head=st_lm,
    )
    return (;
        embedding,
        blocks=Tuple(block_outputs),
        router_logits=Tuple(router_outputs),
        final_hidden,
        logits,
        states,
    )
end
