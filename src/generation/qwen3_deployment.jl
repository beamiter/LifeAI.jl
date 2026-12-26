using BFloat16s: BFloat16
using JSON3
using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, default_rng
using SHA: sha256

const _QWEN3_DEPLOYMENT_PROFILE_FIELDS = Set((
    "schema_version",
    "name",
    "model_id",
    "revision",
    "variant",
    "weight_dtype",
    "context_tokens",
    "max_prompt_tokens",
    "max_new_tokens",
    "prefill_chunk_tokens",
    "prefill_reclaim_interval_chunks",
    "decode_reclaim_interval_tokens",
    "enable_thinking",
    "strategy",
    "temperature",
    "top_k",
    "top_p",
    "minimum_gpu_bytes",
    "workspace_reserve_bytes",
    "asset_manifest",
))

function _qwen3_unique_object_fields(object, label::AbstractString)
    fields = Set{String}()
    duplicates = Set{String}()
    for raw_field in keys(object)
        field = String(raw_field)
        field in fields ? push!(duplicates, field) : push!(fields, field)
    end
    isempty(duplicates) || throw(ArgumentError(
        "duplicate $label field(s): $(join(sort!(collect(duplicates)), ", "))",
    ))
    return fields
end

function _qwen3_profile_string(value, label::AbstractString)
    value isa AbstractString || throw(ArgumentError("$label must be a string"))
    return String(value)
end

function _qwen3_profile_symbol(value, label::AbstractString)
    value isa Symbol || throw(ArgumentError("$label must be a Symbol"))
    return value
end

function _qwen3_profile_positive_float32(value, label::AbstractString)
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

function _qwen3_profile_probability_float32(value, label::AbstractString)
    resolved = _qwen3_profile_positive_float32(value, label)
    isfinite(value) && 0 < value <= 1 || throw(ArgumentError(
        "$label must be finite and in (0, 1]",
    ))
    return resolved
end

"""
    Qwen3DeploymentProfile

Frozen, fail-closed settings for one local Qwen3 deployment. Context limits are
total token limits: the rendered prompt plus requested output must fit inside
`context_tokens`.
"""
struct Qwen3DeploymentProfile
    schema_version::Int
    name::String
    model_id::String
    revision::String
    variant::Symbol
    weight_dtype::Symbol
    context_tokens::Int
    max_prompt_tokens::Int
    max_new_tokens::Int
    prefill_chunk_tokens::Int
    prefill_reclaim_interval_chunks::Int
    decode_reclaim_interval_tokens::Int
    enable_thinking::Bool
    strategy::Symbol
    temperature::Float32
    top_k::Int
    top_p::Float32
    minimum_gpu_bytes::Int
    workspace_reserve_bytes::Int
    asset_manifest::String

    function Qwen3DeploymentProfile(
        schema_version,
        name,
        model_id,
        revision,
        variant,
        weight_dtype,
        context_tokens,
        max_prompt_tokens,
        max_new_tokens,
        prefill_chunk_tokens,
        prefill_reclaim_interval_chunks,
        decode_reclaim_interval_tokens,
        enable_thinking,
        strategy,
        temperature,
        top_k,
        top_p,
        minimum_gpu_bytes,
        workspace_reserve_bytes,
        asset_manifest,
    )
        enable_thinking isa Bool || throw(ArgumentError(
            "enable_thinking must be a boolean",
        ))
        profile = new(
            _strict_host_int(schema_version, "schema_version"),
            _qwen3_profile_string(name, "name"),
            _qwen3_profile_string(model_id, "model_id"),
            _qwen3_profile_string(revision, "revision"),
            _qwen3_profile_symbol(variant, "variant"),
            _qwen3_profile_symbol(weight_dtype, "weight_dtype"),
            _strict_host_int(context_tokens, "context_tokens"),
            _strict_host_int(max_prompt_tokens, "max_prompt_tokens"),
            _strict_host_int(max_new_tokens, "max_new_tokens"),
            _strict_host_int(prefill_chunk_tokens, "prefill_chunk_tokens"),
            _strict_host_int(
                prefill_reclaim_interval_chunks,
                "prefill_reclaim_interval_chunks",
            ),
            _strict_host_int(
                decode_reclaim_interval_tokens,
                "decode_reclaim_interval_tokens",
            ),
            enable_thinking,
            _qwen3_profile_symbol(strategy, "strategy"),
            _qwen3_profile_positive_float32(temperature, "temperature"),
            _strict_host_int(top_k, "top_k"),
            _qwen3_profile_probability_float32(top_p, "top_p"),
            _strict_host_int(minimum_gpu_bytes, "minimum_gpu_bytes"),
            _strict_host_int(
                workspace_reserve_bytes,
                "workspace_reserve_bytes",
            ),
            _qwen3_profile_string(asset_manifest, "asset_manifest"),
        )
        return _validate_qwen3_deployment_profile(profile)
    end
end

function _qwen3_profile_value(object, key::String)
    haskey(object, key) || throw(ArgumentError(
        "Qwen3 deployment profile is missing required field $(repr(key))",
    ))
    return object[key]
end

function _qwen3_json_object(path::AbstractString, label::AbstractString)
    value = try
        JSON3.read(read(path, String))
    catch error
        error isa InterruptException && rethrow()
        throw(ArgumentError(
            "invalid $label JSON in $path: $(sprint(showerror, error))",
        ))
    end
    value isa JSON3.Object || throw(ArgumentError("$label root must be an object"))
    return value
end

function _qwen3_required_string(object, key::String)
    value = _qwen3_profile_value(object, key)
    value isa AbstractString || throw(ArgumentError("$key must be a string"))
    return String(value)
end

function _qwen3_required_integer(object, key::String)
    return _strict_host_int(_qwen3_profile_value(object, key), key)
end

function _qwen3_required_real(object, key::String)
    value = _qwen3_profile_value(object, key)
    value isa Real && !(value isa Bool) || throw(ArgumentError(
        "$key must be numeric",
    ))
    return value
end

function _qwen3_required_bool(object, key::String)
    value = _qwen3_profile_value(object, key)
    value isa Bool || throw(ArgumentError("$key must be a boolean"))
    return Bool(value)
end

function _validate_qwen3_deployment_profile(profile::Qwen3DeploymentProfile)
    profile.schema_version == 1 || throw(ArgumentError(
        "unsupported Qwen3 deployment profile schema_version $(profile.schema_version)",
    ))
    !isempty(profile.name) || throw(ArgumentError(
        "deployment profile name must not be empty",
    ))
    profile.weight_dtype === :bf16 || throw(ArgumentError(
        "the Week 19 deployment runtime currently requires weight_dtype=bf16",
    ))
    profile.context_tokens > 0 || throw(ArgumentError(
        "context_tokens must be positive",
    ))
    profile.max_prompt_tokens > 0 || throw(ArgumentError(
        "max_prompt_tokens must be positive",
    ))
    profile.max_new_tokens > 0 || throw(ArgumentError(
        "max_new_tokens must be positive",
    ))
    profile.prefill_chunk_tokens > 0 || throw(ArgumentError(
        "prefill_chunk_tokens must be positive",
    ))
    profile.prefill_chunk_tokens <= profile.context_tokens || throw(ArgumentError(
        "prefill_chunk_tokens exceeds context_tokens",
    ))
    profile.prefill_reclaim_interval_chunks > 0 || throw(ArgumentError(
        "prefill_reclaim_interval_chunks must be positive",
    ))
    profile.decode_reclaim_interval_tokens > 0 || throw(ArgumentError(
        "decode_reclaim_interval_tokens must be positive",
    ))
    profile.max_prompt_tokens <= profile.context_tokens || throw(ArgumentError(
        "max_prompt_tokens exceeds context_tokens",
    ))
    profile.max_new_tokens <= profile.context_tokens || throw(ArgumentError(
        "max_new_tokens exceeds context_tokens",
    ))
    profile.max_prompt_tokens <= profile.context_tokens - profile.max_new_tokens ||
        throw(ArgumentError(
            "max_prompt_tokens plus max_new_tokens exceeds context_tokens",
        ))
    profile.strategy in (:greedy, :sample) || throw(ArgumentError(
        "strategy must be greedy or sample",
    ))
    isfinite(profile.temperature) && profile.temperature > 0 || throw(ArgumentError(
        "temperature must be finite and positive",
    ))
    profile.top_k > 0 || throw(ArgumentError("top_k must be positive"))
    isfinite(profile.top_p) && 0 < profile.top_p <= 1 || throw(ArgumentError(
        "top_p must be finite and in (0, 1]",
    ))
    profile.minimum_gpu_bytes > 0 || throw(ArgumentError(
        "minimum_gpu_bytes must be positive",
    ))
    profile.workspace_reserve_bytes >= 0 || throw(ArgumentError(
        "workspace_reserve_bytes must be non-negative",
    ))
    !isempty(profile.asset_manifest) || throw(ArgumentError(
        "asset_manifest must not be empty",
    ))

    spec = qwen3_dense_spec(profile.variant)
    profile.model_id == spec.model_id || throw(ArgumentError(
        "profile model_id does not match the frozen $(profile.variant) spec",
    ))
    profile.revision == spec.revision || throw(ArgumentError(
        "profile revision does not match the frozen $(profile.variant) spec",
    ))
    profile.context_tokens <= spec.max_position_embeddings || throw(ArgumentError(
        "profile context exceeds the checkpoint's native position limit",
    ))
    return profile
end

"""
    load_qwen3_deployment_profile(path)

Load and validate a version-1 Qwen3 deployment JSON file. Unknown fields and
values that disagree with the frozen dense-family registry are rejected.
"""
function load_qwen3_deployment_profile(path::AbstractString)
    isfile(path) || throw(ArgumentError("deployment profile does not exist: $path"))
    object = _qwen3_json_object(path, "Qwen3 deployment profile")
    fields = _qwen3_unique_object_fields(object, "Qwen3 deployment profile")
    unknown = sort!(collect(setdiff(
        fields,
        _QWEN3_DEPLOYMENT_PROFILE_FIELDS,
    )))
    isempty(unknown) || throw(ArgumentError(
        "unknown Qwen3 deployment profile field(s): $(join(unknown, ", "))",
    ))

    profile = Qwen3DeploymentProfile(
        _qwen3_required_integer(object, "schema_version"),
        _qwen3_required_string(object, "name"),
        _qwen3_required_string(object, "model_id"),
        _qwen3_required_string(object, "revision"),
        Symbol(_qwen3_required_string(object, "variant")),
        Symbol(_qwen3_required_string(object, "weight_dtype")),
        _qwen3_required_integer(object, "context_tokens"),
        _qwen3_required_integer(object, "max_prompt_tokens"),
        _qwen3_required_integer(object, "max_new_tokens"),
        _qwen3_required_integer(object, "prefill_chunk_tokens"),
        _qwen3_required_integer(object, "prefill_reclaim_interval_chunks"),
        _qwen3_required_integer(object, "decode_reclaim_interval_tokens"),
        _qwen3_required_bool(object, "enable_thinking"),
        Symbol(_qwen3_required_string(object, "strategy")),
        _qwen3_required_real(object, "temperature"),
        _qwen3_required_integer(object, "top_k"),
        _qwen3_required_real(object, "top_p"),
        _qwen3_required_integer(object, "minimum_gpu_bytes"),
        _qwen3_required_integer(object, "workspace_reserve_bytes"),
        _qwen3_required_string(object, "asset_manifest"),
    )
    return profile
end

const _QWEN3_ASSET_MANIFEST_FIELDS = Set((
    "schema_version",
    "model_id",
    "revision",
    "files",
))
const _QWEN3_ASSET_FILE_FIELDS = Set(("name", "size", "sha256"))

function _qwen3_asset_io(operation, label::AbstractString)
    return try
        operation()
    catch error
        error isa InterruptException && rethrow()
        throw(ArgumentError("$label: $(sprint(showerror, error))"))
    end
end

function _qwen3_sha256_file(path::AbstractString)
    return _qwen3_asset_io("could not hash model asset $path") do
        open(path, "r") do io
            bytes2hex(sha256(io))
        end
    end
end

function _qwen3_asset_filesize(path::AbstractString)
    return _qwen3_asset_io("could not read model asset size for $path") do
        metadata = stat(path)
        isfile(metadata) || throw(ArgumentError("model asset is not a regular file"))
        filesize(metadata)
    end
end

function _qwen3_add_asset_bytes(total::Int, file_bytes::Int)
    return try
        Base.checked_add(total, file_bytes)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "asset manifest total byte count exceeds the host integer range",
        ))
    end
end

"""
    verify_qwen3_deployment_assets(model_dir, manifest_path;
                                   model_id=nothing, revision=nothing)

Stream and verify every required local model asset against a frozen manifest
before allocating model memory. Missing/extra manifest fields, unsafe relative
paths, size mismatches, and SHA256 mismatches fail closed.
"""
function verify_qwen3_deployment_assets(
    model_dir::AbstractString,
    manifest_path::AbstractString;
    model_id=nothing,
    revision=nothing,
)
    isdir(model_dir) || throw(ArgumentError("model directory does not exist: $model_dir"))
    isfile(manifest_path) || throw(ArgumentError(
        "asset manifest does not exist: $manifest_path",
    ))
    object = _qwen3_json_object(manifest_path, "Qwen3 asset manifest")
    fields = _qwen3_unique_object_fields(object, "Qwen3 asset manifest")
    unknown = sort!(collect(setdiff(
        fields,
        _QWEN3_ASSET_MANIFEST_FIELDS,
    )))
    isempty(unknown) || throw(ArgumentError(
        "unknown Qwen3 asset manifest field(s): $(join(unknown, ", "))",
    ))
    schema_version = _qwen3_required_integer(object, "schema_version")
    schema_version == 1 || throw(ArgumentError(
        "unsupported Qwen3 asset manifest schema_version $schema_version",
    ))
    manifest_model_id = _qwen3_required_string(object, "model_id")
    manifest_revision = _qwen3_required_string(object, "revision")
    !isempty(manifest_model_id) || throw(ArgumentError(
        "asset manifest model_id must not be empty",
    ))
    !isempty(manifest_revision) || throw(ArgumentError(
        "asset manifest revision must not be empty",
    ))
    if model_id !== nothing
        expected_model_id = _qwen3_profile_string(model_id, "model_id")
        expected_model_id == manifest_model_id || throw(ArgumentError(
            "asset manifest model_id does not match the deployment profile",
        ))
    end
    if revision !== nothing
        expected_revision = _qwen3_profile_string(revision, "revision")
        expected_revision == manifest_revision || throw(ArgumentError(
            "asset manifest revision does not match the deployment profile",
        ))
    end
    files = _qwen3_profile_value(object, "files")
    files isa JSON3.Array || throw(ArgumentError("asset manifest files must be an array"))
    isempty(files) && throw(ArgumentError("asset manifest files must not be empty"))

    seen = Set{String}()
    verified = NamedTuple[]
    total_bytes = 0
    for entry in files
        entry isa JSON3.Object || throw(ArgumentError(
            "each asset manifest file entry must be an object",
        ))
        entry_fields = _qwen3_unique_object_fields(entry, "asset file entry")
        entry_unknown = sort!(collect(setdiff(
            entry_fields,
            _QWEN3_ASSET_FILE_FIELDS,
        )))
        isempty(entry_unknown) || throw(ArgumentError(
            "unknown asset file field(s): $(join(entry_unknown, ", "))",
        ))
        name = _qwen3_required_string(entry, "name")
        basename(name) == name && !isempty(name) || throw(ArgumentError(
            "asset file names must be non-empty basenames",
        ))
        name in seen && throw(ArgumentError("duplicate asset manifest file: $name"))
        push!(seen, name)
        expected_size = _qwen3_required_integer(entry, "size")
        expected_size >= 0 || throw(ArgumentError("asset size must be non-negative"))
        raw_sha256 = _qwen3_required_string(entry, "sha256")
        occursin(r"^[0-9A-Fa-f]{64}\z", raw_sha256) || throw(ArgumentError(
            "asset sha256 must contain exactly 64 hexadecimal digits",
        ))
        expected_sha256 = lowercase(raw_sha256)
        path = joinpath(model_dir, name)
        isfile(path) || throw(ArgumentError("required model asset is missing: $path"))
        actual_size = _qwen3_asset_filesize(path)
        actual_size == expected_size || throw(ArgumentError(
            "model asset size mismatch for $name: expected $expected_size, got $actual_size",
        ))
        total_bytes = _qwen3_add_asset_bytes(total_bytes, actual_size)
        actual_sha256 = _qwen3_sha256_file(path)
        actual_sha256 == expected_sha256 || throw(ArgumentError(
            "model asset SHA256 mismatch for $name",
        ))
        push!(verified, (;
            name,
            size=actual_size,
            sha256=actual_sha256,
        ))
    end

    # `load_safetensors(model_dir)` gives the single-file checkpoint precedence
    # over the sharded index. Reject any unverified loader candidate so that an
    # old or injected file cannot replace the exact checkpoint just validated.
    for loader_candidate in ("model.safetensors", "model.safetensors.index.json")
        candidate_path = joinpath(model_dir, loader_candidate)
        if isfile(candidate_path) && !(loader_candidate in seen)
            throw(ArgumentError(
                "unverified HuggingFace loader candidate is present: $candidate_path",
            ))
        end
    end

    return (;
        model_id=manifest_model_id,
        revision=manifest_revision,
        files=Tuple(verified),
        total_bytes,
    )
end

"""
    qwen3_kv_cache_bytes(model_or_spec, context_tokens;
                         batch_size=1, dtype_bytes=2)

Exact logical K/V tensor bytes for a dense Qwen3 cache:
`layers * K/V * head_dim * kv_heads * tokens * batch * dtype_bytes`.
Allocator metadata and attention/GEMM workspaces are deliberately excluded.
"""
function qwen3_kv_cache_bytes(
    model_or_spec,
    context_tokens::Integer;
    batch_size::Integer=1,
    dtype_bytes::Integer=2,
)
    context = _strict_host_int(context_tokens, "context_tokens")
    batch = _strict_host_int(batch_size, "batch_size")
    element_bytes = _strict_host_int(dtype_bytes, "dtype_bytes")
    context >= 0 || throw(ArgumentError("context_tokens must be non-negative"))
    batch > 0 || throw(ArgumentError("batch_size must be positive"))
    element_bytes > 0 || throw(ArgumentError("dtype_bytes must be positive"))
    factors = (
        _strict_host_int(model_or_spec.num_layers, "model num_layers"),
        2,
        _strict_host_int(model_or_spec.head_dim, "model head_dim"),
        _strict_host_int(model_or_spec.num_kv_heads, "model num_kv_heads"),
        context,
        batch,
        element_bytes,
    )
    bytes = 1
    try
        for factor in factors
            bytes = Base.checked_mul(bytes, factor)
        end
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("KV cache byte count overflows Int"))
    end
    return bytes
end

"""
    HFQwen3BF16Session

Reusable batch-1 runtime for native-BF16 or weight-only-quantized Qwen3
parameters consumed by the LifeAI BF16 accelerator kernels. RoPE tables and a
fixed-capacity KV cache are allocated once. Each request resets only the
logical cache position.
"""
struct _HFQwen3BF16SessionValidated end
const _HF_QWEN3_BF16_SESSION_VALIDATED = _HFQwen3BF16SessionValidated()

struct _HFQwen3BF16SessionContract
    sources::Tuple
    cache_layers::Tuple
    metadata_signature::Tuple
    context_tokens::Int
    prefill_chunk_tokens::Int
end

function _qwen3_session_metadata_signature(tokenizer, generation_config)
    return (tokenizer.bos_id, tokenizer.pad_id, tokenizer.eos_id,
        Tuple(tokenizer.eos_ids), generation_config.bos_id,
        generation_config.pad_id, Tuple(generation_config.eos_ids),
        generation_config.do_sample, generation_config.temperature,
        generation_config.top_k, generation_config.top_p,
        String(generation_config.transformers_version))
end

mutable struct HFQwen3BF16Session{M,P,T,G,C,S}
    model::M
    parameters::P
    tokenizer::T
    generation_config::G
    cos_table::C
    sin_table::S
    caches::Vector{Any}
    position::Int
    context_tokens::Int
    prefill_chunk_tokens::Int

    contract::_HFQwen3BF16SessionContract

    function HFQwen3BF16Session(
        ::_HFQwen3BF16SessionValidated,
        model::M,
        parameters::P,
        tokenizer::T,
        generation_config::G,
        cos_table::C,
        sin_table::S,
        caches::Vector{Any},
        position::Int,
        context_tokens::Int,
        prefill_chunk_tokens::Int,
        contract::_HFQwen3BF16SessionContract,
    ) where {M,P,T,G,C,S}
        return new{M,P,T,G,C,S}(model, parameters, tokenizer,
            generation_config, cos_table, sin_table, caches, position,
            context_tokens, prefill_chunk_tokens, contract)
    end
end

function _qwen3_session_array_contract(
    value,
    shape::Tuple,
    label::AbstractString,
    device,
)
    value isa AbstractArray || throw(ArgumentError("$label must be an array"))
    ndims(value) == length(shape) || throw(DimensionMismatch(
        "$label must be $(length(shape))-dimensional",
    ))
    all(
        dimension -> axes(value, dimension) == Base.OneTo(size(value, dimension)),
        eachindex(shape),
    ) || throw(ArgumentError("$label must use one-based axes"))
    size(value) == shape || throw(DimensionMismatch(
        "$label must have shape $shape; got $(size(value))",
    ))
    eltype(value) === BFloat16 || throw(ArgumentError(
        "$label must contain BFloat16 values",
    ))
    get_device(value) == device || throw(ArgumentError(
        "$label must reside on the Qwen3 session parameter device",
    ))
    return nothing
end

function _qwen3_validate_session_parameter_source(
    model::GPTModel,
    parameters,
)
    hasproperty(parameters, :token_embedding) &&
        hasproperty(parameters.token_embedding, :weight) || throw(ArgumentError(
            "Qwen3 parameters must expose token_embedding.weight",
        ))
    embedding = parameters.token_embedding.weight
    embedding isa AbstractMatrix || throw(ArgumentError(
        "Qwen3 token embedding weight must be a matrix",
    ))
    device = get_device(embedding)
    _qwen3_session_array_contract(
        embedding,
        (model.d_model, model.vocab_size),
        "Qwen3 token embedding weight",
        device,
    )
    return device
end

function _qwen3_validate_session_tokenizer_source(
    model::GPTModel,
    tokenizer,
    generation_config,
)
    tokenizer isa HFQwen3Tokenizer || throw(ArgumentError(
        "Qwen3 BF16 sessions require an HFQwen3Tokenizer",
    ))
    tokenizer.profile === :generation || throw(ArgumentError(
        "Qwen3 BF16 sessions require the text-generation tokenizer profile",
    ))
    vocab_size(tokenizer) <= model.vocab_size || throw(ArgumentError(
        "tokenizer vocabulary exceeds the model vocabulary",
    ))
    expected = hf_generation_config(tokenizer)
    fields = (:bos_id, :eos_ids, :pad_id, :do_sample, :temperature,
        :top_k, :top_p, :transformers_version)
    all(hasproperty(generation_config, field) for field in fields) ||
        throw(ArgumentError(
            "generation_config must expose the validated Qwen3 generation fields",
        ))
    all(isequal(getproperty(generation_config, field), getproperty(expected, field))
        for field in (:bos_id, :eos_ids, :pad_id)) || throw(ArgumentError(
            "generation_config token ids must match the tokenizer metadata",
        ))
    generation_config.do_sample isa Bool || throw(ArgumentError(
        "generation_config do_sample must be Bool",
    ))
    _hf_sampling_options(generation_config.temperature,
        generation_config.top_k, generation_config.top_p)
    generation_config.transformers_version isa AbstractString &&
        !isempty(generation_config.transformers_version) || throw(ArgumentError(
            "generation_config transformers_version must be a non-empty string",
        ))
    return nothing
end

function _qwen3_record_bf16_session_storage!(
    storages::Vector{Tuple{String,Any}},
    label::AbstractString,
    storage::AbstractArray,
)
    resolved_label = String(label)
    for (existing_label, existing) in storages
        Base.mightalias(storage, existing) && throw(ArgumentError(
            "Qwen3 session $resolved_label and $existing_label must use " *
            "non-overlapping storage",
        ))
    end
    push!(storages, (resolved_label, storage))
    return nothing
end

function _qwen3_validate_session_storage(
    model::GPTModel,
    parameters,
    cos_table,
    sin_table,
    caches,
    context_tokens::Int,
    ;
    check_distinct::Bool=true,
)
    reference = parameters.token_embedding.weight
    device = get_device(reference)
    rope_shape = (model.head_dim ÷ 2, context_tokens)
    _qwen3_session_array_contract(
        cos_table,
        rope_shape,
        "Qwen3 session cosine table",
        device,
    )
    _qwen3_session_array_contract(
        sin_table,
        rope_shape,
        "Qwen3 session sine table",
        device,
    )
    caches isa Vector{Any} || throw(ArgumentError(
        "Qwen3 session caches must be a Vector{Any}",
    ))
    length(caches) == model.num_layers || throw(DimensionMismatch(
        "Qwen3 session cache layer count must match model.num_layers",
    ))
    cache_shape = (model.head_dim, model.num_kv_heads, context_tokens, 1)
    # The pairwise proof runs once before the session contract captures both
    # RoPE tables, the cache vector, and every immutable cache wrapper. That
    # freezes the storage topology: consumers can recheck those identities
    # without an O(L^2) alias scan on every decode step.
    storages = check_distinct ? Tuple{String,Any}[] : nothing
    if check_distinct
        _qwen3_record_bf16_session_storage!(
            storages,
            "cosine table",
            cos_table,
        )
        _qwen3_record_bf16_session_storage!(
            storages,
            "sine table",
            sin_table,
        )
    end
    for (index, cache) in enumerate(caches)
        cache isa BF16AStaticLayerCache || throw(ArgumentError(
            "Qwen3 session cache layer $index must be BF16AStaticLayerCache storage",
        ))
        for (kind, storage) in (("key", cache.keys), ("value", cache.values))
            _qwen3_session_array_contract(
                storage,
                cache_shape,
                "Qwen3 session cache layer $index $kind storage",
                device,
            )
            if check_distinct
                _qwen3_record_bf16_session_storage!(
                    storages,
                    "cache layer $index $kind storage",
                    storage,
                )
            end
        end
    end
    return nothing
end

function _validate_hf_qwen3_bf16_session(session::HFQwen3BF16Session)
    contract = session.contract
    session.context_tokens == contract.context_tokens || throw(ArgumentError(
        "Qwen3 session context_tokens changed after initialization",
    ))
    session.prefill_chunk_tokens == contract.prefill_chunk_tokens ||
        throw(ArgumentError(
            "Qwen3 session prefill_chunk_tokens changed after initialization",
        ))
    0 <= session.position <= session.context_tokens || throw(ArgumentError(
        "Qwen3 session position must be in 0:context_tokens",
    ))
    sources = (session.model, session.parameters, session.tokenizer,
        session.generation_config, session.cos_table, session.sin_table,
        session.caches)
    all(sources[index] === contract.sources[index]
        for index in eachindex(sources)) || throw(ArgumentError(
            "Qwen3 session source changed after initialization",
        ))
    metadata = _qwen3_session_metadata_signature(
        session.tokenizer,
        session.generation_config,
    )
    isequal(metadata, contract.metadata_signature) || throw(ArgumentError(
        "Qwen3 session tokenizer/generation metadata changed after initialization",
    ))
    _qwen3_validate_session_storage(
        session.model,
        session.parameters,
        session.cos_table,
        session.sin_table,
        session.caches,
        session.context_tokens,
        check_distinct=false,
    )
    all(
        session.caches[index] === contract.cache_layers[index]
        for index in eachindex(session.caches)
    ) || throw(ArgumentError(
        "Qwen3 session cache layer source changed after initialization",
    ))
    return nothing
end

function _qwen3_session_window_preflight(
    context_tokens,
    prefill_chunk_tokens,
)
    context = _strict_host_int(context_tokens, "context_tokens")
    chunk = _strict_host_int(prefill_chunk_tokens, "prefill_chunk_tokens")
    context > 0 || throw(ArgumentError("context_tokens must be positive"))
    0 < chunk <= context || throw(ArgumentError(
        "prefill_chunk_tokens must be in 1:context_tokens",
    ))
    return (; context_tokens=context, prefill_chunk_tokens=chunk)
end

function _qwen3_session_cache(reference, model::GPTModel, context_tokens::Int)
    shape = (
        model.head_dim,
        model.num_kv_heads,
        context_tokens,
        1,
    )
    return Any[
        BF16AStaticLayerCache(
            similar(reference, BFloat16, shape),
            similar(reference, BFloat16, shape),
        )
        for _ in 1:model.num_layers
    ]
end

"""
    init_hf_qwen3_bf16_session(bundle; context_tokens, prefill_chunk_tokens=128)

Create a reusable runtime from a loaded bundle whose parameter tree already
lives on the desired device. The static cache is allocated eagerly so an
insufficient-memory failure happens before the first request.
"""
function init_hf_qwen3_bf16_session(
    bundle;
    context_tokens::Integer=bundle.model.max_seq_len,
    prefill_chunk_tokens::Integer=128,
)
    window = _qwen3_session_window_preflight(
        context_tokens,
        prefill_chunk_tokens,
    )
    model = bundle.model
    parameters = bundle.parameters
    tokenizer = bundle.tokenizer
    _qwen3_validate_semantics(model)
    context = window.context_tokens
    chunk = window.prefill_chunk_tokens
    context <= model.max_seq_len || throw(ArgumentError(
        "context_tokens must be in 1:model.max_seq_len",
    ))
    generation_config = if hasproperty(bundle, :generation_config)
        bundle.generation_config
    elseif tokenizer isa HFQwen3Tokenizer
        hf_generation_config(tokenizer)
    else
        throw(ArgumentError("Qwen3 BF16 sessions require an HFQwen3Tokenizer"))
    end
    _qwen3_validate_session_parameter_source(model, parameters)
    _qwen3_validate_session_tokenizer_source(
        model,
        tokenizer,
        generation_config,
    )

    rope = first(values(model.blocks.layers)).attn.rope
    to_device = _bf16a_device_mover(parameters.token_embedding.weight)
    cos_table, sin_table = _bf16_rope_tables(rope, context; to_device)
    caches = _qwen3_session_cache(
        parameters.token_embedding.weight,
        model,
        context,
    )
    _qwen3_validate_session_storage(
        model,
        parameters,
        cos_table,
        sin_table,
        caches,
        context,
    )
    contract = _HFQwen3BF16SessionContract(
        (model, parameters, tokenizer, generation_config, cos_table,
            sin_table, caches),
        Tuple(caches),
        _qwen3_session_metadata_signature(tokenizer, generation_config),
        context,
        chunk,
    )
    return HFQwen3BF16Session(
        _HF_QWEN3_BF16_SESSION_VALIDATED,
        model,
        parameters,
        tokenizer,
        generation_config,
        cos_table,
        sin_table,
        caches,
        0,
        context,
        chunk,
        contract,
    )
end

"""
    load_hf_qwen3_bf16_session(model_dir; to_device=identity, ...)

Load a local checkpoint and construct a reusable BF16 session. This API does
not establish checkpoint provenance; callers that require frozen assets must
run `verify_qwen3_deployment_assets` first.
`to_device=CUDA.cu` selects CUDA without making CUDA a hard dependency of this
module's public API.
"""
function load_hf_qwen3_bf16_session(
    model_dir::AbstractString;
    context_tokens::Integer=4096,
    prefill_chunk_tokens::Integer=128,
    revision::AbstractString="",
    variant=nothing,
    to_device=identity,
)
    window = _qwen3_session_window_preflight(
        context_tokens,
        prefill_chunk_tokens,
    )
    resolved_variant = variant === nothing ?
        nothing : qwen3_dense_spec(variant).variant
    isdir(model_dir) || throw(ArgumentError(
        "model directory does not exist: $model_dir",
    ))
    loaded = load_hf_qwen3_bundle(
        model_dir;
        max_seq_len=window.context_tokens,
        weight_dtype=BFloat16,
        revision,
        variant=resolved_variant,
    )
    parameters = to_device(loaded.parameters)
    device_bundle = merge(loaded, (; parameters))
    return init_hf_qwen3_bf16_session(
        device_bundle;
        context_tokens=window.context_tokens,
        prefill_chunk_tokens=window.prefill_chunk_tokens,
    )
end

"""
    reset_hf_qwen3_bf16_session!(session)

Forget the logical request prefix. Static buffers are intentionally retained
and overwritten on the next request.
"""
function reset_hf_qwen3_bf16_session!(session::HFQwen3BF16Session)
    _validate_hf_qwen3_bf16_session(session)
    session.position = 0
    return session
end

function _qwen3_session_token_vector(session, tokens)
    values = vec(_strict_host_int_array(
        tokens,
        "Qwen3 session prompt token",
    ))
    isempty(values) && throw(ArgumentError("prompt must contain at least one token"))
    _validate_generation_ids(values, session.model.vocab_size)
    return values
end

function _qwen3_session_callback_preflight(callback, label::AbstractString)
    callback === nothing && return nothing
    applicable(callback, 1) || throw(ArgumentError(
        "$label must accept one integer argument",
    ))
    return callback
end

"""
    prefill_hf_qwen3_bf16!(session, prompt_tokens)

Reset and prefill a request in bounded chunks. Only the final prompt position
is projected to vocabulary logits and no parity trace is retained.
"""
function prefill_hf_qwen3_bf16!(
    session::HFQwen3BF16Session,
    prompt_tokens,
    ;
    on_chunk=nothing,
)
    _validate_hf_qwen3_bf16_session(session)
    tokens = _qwen3_session_token_vector(session, prompt_tokens)
    length(tokens) <= session.context_tokens || throw(ArgumentError(
        "prompt exceeds the session context_tokens limit",
    ))
    _qwen3_session_callback_preflight(on_chunk, "on_chunk")
    reset_hf_qwen3_bf16_session!(session)
    logits = nothing
    for first_index in 1:session.prefill_chunk_tokens:length(tokens)
        _validate_hf_qwen3_bf16_session(session)
        last_index = min(
            first_index + session.prefill_chunk_tokens - 1,
            length(tokens),
        )
        chunk = reshape(tokens[first_index:last_index], :, 1)
        chunk_tokens = size(chunk, 1)
        key_tokens = session.position + chunk_tokens
        mask = _bf16a_device_mover(session.parameters.token_embedding.weight)(
            _bf16a_causal_mask(chunk_tokens, key_tokens),
        )
        result = _bf16a_forward_pass(
            session.model,
            session.parameters,
            chunk,
            session.caches,
            session.cos_table,
            session.sin_table,
            mask;
            start_pos=session.position + 1,
            project_last_token_only=true,
            project_logits=last_index == length(tokens),
            capture_trace=false,
        )
        result.logits === nothing || (logits = result.logits)
        session.position = key_tokens
        on_chunk === nothing || on_chunk(session.position)
    end
    return logits
end

"""
    decode_hf_qwen3_bf16!(session, token)

Append one LifeAI 1-based token id to the preallocated cache and return logits
for that position.
"""
function decode_hf_qwen3_bf16!(
    session::HFQwen3BF16Session,
    token::Integer,
)
    _validate_hf_qwen3_bf16_session(session)
    session.position > 0 || throw(ArgumentError(
        "call prefill_hf_qwen3_bf16! before decode",
    ))
    session.position < session.context_tokens || throw(ArgumentError(
        "Qwen3 session context is full",
    ))
    token_id = _strict_host_int(token, "Qwen3 session decode token")
    _validate_generation_ids([token_id], session.model.vocab_size)
    result = _bf16a_forward_pass(
        session.model,
        session.parameters,
        reshape([token_id], 1, 1),
        session.caches,
        session.cos_table,
        session.sin_table,
        nothing;
        start_pos=session.position + 1,
        project_last_token_only=true,
        capture_trace=false,
    )
    session.position += 1
    return result.logits
end

function _qwen3_bf16_scoring_ids(source, prompt_tokens)
    tokens = prompt_tokens isa AbstractString ?
        encode(source.tokenizer, prompt_tokens; add_special_tokens=false) : prompt_tokens
    return _qwen3_session_token_vector(source, tokens)
end

# Depth-first traversal keeps every ancestor in place. Start each branch
# at its saved parent, overwriting the next KV slot before reading it.
function _qwen3_bf16_prefix_decoder(session)
    function advance(id, position)
        session.position = position
        next_logits = decode_hf_qwen3_bf16!(session, id)
        return next_logits, session.position
    end
    return advance
end

"""
    prepare_hf_qwen3_bf16_scoring(bundle, prompt_tokens;
                                  max_candidate_tokens, prefill_chunk_tokens=128)

Prefill a raw string or one-based prompt IDs once for repeated calls to
`score_hf_continuations(prepared, candidates; ranking=:sum)`. Strings are
encoded independently without a chat template or added special tokens.

Supply a BF16 bundle or an existing [`HFQwen3BF16Session`](@ref). The prepared
scorer shares read-only weights and tokenizer metadata and allocates private
RoPE tables and a KV cache with exactly `length(prompt_ids) + max_candidate_tokens - 1`
positions. This must fit `model.max_seq_len`. The source session's own cache
capacity and current position are independent and remain unchanged. A positive
`prefill_chunk_tokens` is capped at the private capacity.
"""
function prepare_hf_qwen3_bf16_scoring(
    bundle,
    prompt_tokens;
    max_candidate_tokens,
    prefill_chunk_tokens=128,
)
    if bundle isa HFQwen3BF16Session
        _validate_hf_qwen3_bf16_session(bundle)
        # Leave the source session's mutable generation settings behind.
        bundle = (; bundle.model, bundle.parameters, bundle.tokenizer)
    end
    limit = _hf_scoring_limit(max_candidate_tokens)
    chunk = _strict_host_int(prefill_chunk_tokens, "prefill_chunk_tokens")
    chunk > 0 || throw(ArgumentError("prefill_chunk_tokens must be positive"))
    prompt_ids = _qwen3_bf16_scoring_ids(bundle, prompt_tokens)
    _hf_generation_limits(bundle.model, length(prompt_ids), limit)
    capacity = length(prompt_ids) + (limit - 1)
    session = init_hf_qwen3_bf16_session(bundle;
        context_tokens=capacity, prefill_chunk_tokens=min(chunk, capacity))
    logits = prefill_hf_qwen3_bf16!(session, prompt_ids)
    return _hf_scoring_prompt(_qwen3_bf16_prefix_decoder(session), prompt_ids,
        session.tokenizer, session.model.vocab_size, limit, logits, session.position)
end

"""
    score_hf_qwen3_bf16!(session, prompt_tokens, candidates; ranking=:sum)

Score complete candidate continuations under the raw model distribution.
Pass a prompt and candidates as one-based token IDs or as strings. Strings
are encoded independently without a chat template or added special tokens.
Pass a [`HFCandidateSet`](@ref) to reuse the same answers across prompts.
Candidates may repeat or be prefixes of one another. Use `ranking=:mean`
to rank by mean log probability per token instead of total log probability.

The result contains `prompt_ids`, per-candidate `results` in input order,
`best_index`, `ranking` and `decode_steps`. The session prefills the prompt
once and decodes each distinct nonempty proper prefix once. The last token
of a candidate needs no cache slot. On success only the prompt remains
active, so the next decode can append a chosen token. Invalid arguments
leave the cache unchanged. An execution failure resets the logical position.
"""
function score_hf_qwen3_bf16!(
    session::HFQwen3BF16Session,
    prompt_tokens,
    candidates;
    ranking=:sum,
)
    _validate_hf_qwen3_bf16_session(session)
    prompt_ids = _qwen3_bf16_scoring_ids(session, prompt_tokens)
    prepared = _hf_prepare_continuations(candidates, session.model.vocab_size;
        tokenizer=session.tokenizer, ranking)
    length(prompt_ids) <= session.context_tokens - (prepared.longest - 1) ||
        throw(ArgumentError("prompt plus candidate prefixes exceeds session context_tokens"))

    try
        logits = prefill_hf_qwen3_bf16!(session, prompt_ids)
        result = _hf_score_continuations(_qwen3_bf16_prefix_decoder(session),
            prompt_ids, prepared, logits, session.position)
        session.position = length(prompt_ids)
        return result
    catch
        session.position = 0
        rethrow()
    end
end

function _qwen3_session_strategy(
    session::HFQwen3BF16Session,
    strategy::Symbol,
)
    strategy in (:greedy, :sample, :config) || throw(ArgumentError(
        "strategy must be :greedy, :sample, or :config",
    ))
    return strategy === :config ?
        (session.generation_config.do_sample ? :sample : :greedy) : strategy
end

function _qwen3_session_choice(
    logits,
    host,
    strategy::Symbol,
    rng::AbstractRNG;
    temperature,
    top_k,
    top_p,
    min_p=nothing,
    repetition=nothing,
    token_policy=nothing,
    top_logprobs=nothing,
    sample_uniform=nothing,
    workspace=nothing,
)
    return strategy === :greedy ?
        _hf_greedy_choice(logits, host, false; repetition, token_policy, top_logprobs) :
        _hf_sample_choice(
            logits,
            host,
            rng;
            temperature,
            top_k,
            top_p,
            min_p,
            repetition,
            token_policy,
            top_logprobs,
            sample_uniform,
            workspace,
        )
end

"""
    generate_hf_qwen3_bf16!(session, prompt_tokens; kwargs...)

Generate token ids from a reusable accelerator session with EOS stopping,
greedy or official temperature/top-k/top-p sampling, and per-phase timings.
When the resolved strategy is `:sample`, `min_p` optionally filters the
remaining candidates by probability relative to the most likely token.
Use `on_text(piece)` for complete UTF-8 fragments of the completion. It runs
after `on_token(token_id)` and can return `:stop` to end with `:callback`.
An EOS token takes priority. The return value of `on_token` is ignored.
`stop_strings` hides matched delimiters from `on_text` and `completion`
and stops with `:stop_string`, as in [`generate_hf_text`](@ref).
Both strategies support `repetition_penalty`, `presence_penalty` and
`frequency_penalty`. All three use the same `repetition_window` and
`penalize_prompt` settings. History starts fresh for every request.
Use `allowed_token_ids` to restrict either strategy to a nonempty vector
or tuple of one-based IDs. Alternatively, `allowed_token_sequences` restricts
the completion to one of the supplied sequences and stops with `:sequence`
as in [`generate_hf_text`](@ref). It also accepts a [`HFCandidateSet`](@ref).
`logit_bias` maps one-based IDs to score offsets
in [-100, 100] applied after history penalties and before temperature scaling.
Use `top_logprobs` for raw model log probabilities as in [`generate_hf_text`](@ref).
"""
function generate_hf_qwen3_bf16!(
    session::HFQwen3BF16Session,
    prompt_tokens;
    max_new_tokens=512,
    strategy::Symbol=:config,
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
    stop_token_ids=nothing,
    stop_strings=nothing,
    on_token=nothing,
    on_text=nothing,
    on_prefill_chunk=nothing,
)
    _validate_hf_qwen3_bf16_session(session)
    requested = _strict_host_int(max_new_tokens, "max_new_tokens")
    requested >= 0 || throw(ArgumentError("max_new_tokens must be non-negative"))
    requested <= session.context_tokens || throw(ArgumentError(
        "requested output exceeds session context_tokens",
    ))
    prompt_ids = _qwen3_session_token_vector(session, prompt_tokens)
    length(prompt_ids) <= session.context_tokens - requested || throw(ArgumentError(
        "prompt plus requested output exceeds session context_tokens",
    ))
    resolved_strategy = _qwen3_session_strategy(session, strategy)
    resolved_strategy === :sample || min_p === nothing || throw(ArgumentError(
        "min_p requires a sampling strategy",
    ))
    resolved_temperature = temperature === nothing ?
        session.generation_config.temperature : temperature
    resolved_top_k = top_k === nothing ? session.generation_config.top_k : top_k
    resolved_top_p = top_p === nothing ? session.generation_config.top_p : top_p
    if resolved_strategy === :sample
        options = _hf_sampling_options(
            resolved_temperature,
            resolved_top_k,
            resolved_top_p; min_p,
        )
        resolved_temperature = options.temperature
        resolved_top_k = options.top_k
        resolved_top_p = options.top_p
        min_p = options.min_p
    end
    raw_stop_token_ids = stop_token_ids === nothing ?
        session.tokenizer.eos_ids : stop_token_ids
    stops = _qwen3_stop_token_set(
        raw_stop_token_ids,
        session.model.vocab_size,
    )

    policy = _hf_repetition_policy(repetition_penalty, repetition_window, penalize_prompt;
        presence_penalty, frequency_penalty)
    token_policy = _hf_token_policy(session.model.vocab_size;
        allowed_token_ids, allowed_token_sequences, logit_bias)
    cursor = _hf_sequence_cursor(token_policy, requested, stops)
    top_logprobs = _hf_logprob_count(top_logprobs, session.model.vocab_size)
    stream = _qwen3_text_stream(session.tokenizer, on_text; stop_strings)
    if requested == 0
        reset_hf_qwen3_bf16_session!(session)
        return (;
            prompt_ids,
            generated_ids=Int[],
            token_ids=copy(prompt_ids),
            completion="",
            stop_reason=:length,
            strategy=resolved_strategy,
            prefill_seconds=0.0,
            decode_seconds=0.0,
            tokens_per_second=0.0,
            trace=(),
        )
    end

    _qwen3_session_callback_preflight(on_token, "on_token")
    _qwen3_session_callback_preflight(
        on_prefill_chunk,
        "on_prefill_chunk",
    )

    repetition = _hf_repetition_history(policy, prompt_ids)
    workspace = resolved_strategy === :sample ? _SamplingWorkspace() : nothing
    prefill_started = time_ns()
    logits = prefill_hf_qwen3_bf16!(
        session,
        prompt_ids;
        on_chunk=on_prefill_chunk,
    )
    host = cpu_device()
    generated_ids = Int[]
    trace = NamedTuple[]
    token_id, token_trace = _qwen3_session_choice(
        logits,
        host,
        resolved_strategy,
        rng;
        temperature=resolved_temperature,
        top_k=resolved_top_k,
        top_p=resolved_top_p,
        min_p,
        repetition,
        token_policy=_hf_step_policy(token_policy, cursor),
        top_logprobs,
        workspace,
    )
    prefill_seconds = (time_ns() - prefill_started) / 1.0e9
    push!(generated_ids, token_id)
    push!(trace, merge((; step=1), token_trace))
    stop_reason = _qwen3_session_notify!(on_token, stream, token_id, stops, requested == 1, cursor)

    decode_started = time_ns()
    if stop_reason === :length
        for step in 2:requested
            logits = decode_hf_qwen3_bf16!(session, token_id)
            token_id, token_trace = _qwen3_session_choice(
                logits,
                host,
                resolved_strategy,
                rng;
                temperature=resolved_temperature,
                top_k=resolved_top_k,
                top_p=resolved_top_p,
                min_p,
                repetition,
                token_policy=_hf_step_policy(token_policy, cursor),
                top_logprobs,
                workspace,
            )
            push!(generated_ids, token_id)
            push!(trace, merge((; step), token_trace))
            stop_reason = _qwen3_session_notify!(on_token, stream, token_id, stops,
                step == requested, cursor)
            stop_reason === :length || break
        end
    end
    decode_seconds = (time_ns() - decode_started) / 1.0e9
    decoded_tokens = max(0, length(generated_ids) - 1)
    return (;
        prompt_ids,
        generated_ids,
        token_ids=vcat(prompt_ids, generated_ids),
        completion=_qwen3_completion(session.tokenizer, generated_ids, stream),
        stop_reason,
        strategy=resolved_strategy,
        prefill_seconds,
        decode_seconds,
        tokens_per_second=decoded_tokens == 0 || decode_seconds == 0 ?
            0.0 : decoded_tokens / decode_seconds,
        trace=Tuple(trace),
    )
end

function _qwen3_render_chat(session::HFQwen3BF16Session, messages, enable_thinking::Bool)
    prompt = apply_qwen3_chat_template(
        session.tokenizer,
        messages;
        add_generation_prompt=true,
        enable_thinking,
    )
    ids = encode(session.tokenizer, prompt; add_special_tokens=false)
    return prompt, ids
end

"""
    fit_qwen3_chat_context(session, messages; max_prompt_tokens,
                           enable_thinking=false)

Render chat history and, when necessary, drop the oldest non-system turn pairs
until it fits. The leading system message and newest message are never dropped.
"""
function fit_qwen3_chat_context(
    session::HFQwen3BF16Session,
    messages;
    max_prompt_tokens,
    enable_thinking::Bool=false,
)
    _validate_hf_qwen3_bf16_session(session)
    limit = _strict_host_int(max_prompt_tokens, "max_prompt_tokens")
    0 < limit <= session.context_tokens || throw(ArgumentError(
        "max_prompt_tokens must be in 1:session.context_tokens",
    ))
    retained = collect(messages)
    isempty(retained) && throw(ArgumentError("chat messages must not be empty"))
    dropped = 0
    while true
        prompt, ids = _qwen3_render_chat(session, retained, enable_thinking)
        length(ids) <= limit && return (;
            messages=retained,
            prompt,
            prompt_ids=ids,
            dropped_messages=dropped,
        )
        protected_prefix = String(_hf_message_value(
            first(retained),
            :role;
            required=true,
        )) == "system" ? 1 : 0
        first_droppable = protected_prefix + 1
        first_droppable < length(retained) || throw(ArgumentError(
            "newest chat message cannot fit within max_prompt_tokens",
        ))
        remove_count = 1
        role = String(_hf_message_value(
            retained[first_droppable],
            :role;
            required=true,
        ))
        if role == "user" && first_droppable + 1 < length(retained)
            next_role = String(_hf_message_value(
                retained[first_droppable + 1],
                :role;
                required=true,
            ))
            next_role == "assistant" && (remove_count = 2)
        end
        # A dropped assistant turn takes its tool results with it: leaving them behind
        # would render a `<tool_response>` user block with nothing that requested it.
        while first_droppable + remove_count <= length(retained) - 1 &&
              String(_hf_message_value(
                  retained[first_droppable + remove_count],
                  :role;
                  required=true,
              )) == "tool"
            remove_count += 1
        end
        deleteat!(retained, first_droppable:(first_droppable + remove_count - 1))
        dropped += remove_count
    end
end

function _qwen3_text_generation_options(
    session::HFQwen3BF16Session,
    max_new_tokens,
    max_prompt_tokens,
)
    _validate_hf_qwen3_bf16_session(session)
    requested = _strict_host_int(max_new_tokens, "max_new_tokens")
    requested >= 0 || throw(ArgumentError(
        "max_new_tokens must be non-negative",
    ))
    requested < session.context_tokens || throw(ArgumentError(
        "max_new_tokens must be less than session.context_tokens",
    ))
    available = try
        Base.Checked.checked_sub(session.context_tokens, requested)
    catch error
        error isa OverflowError || rethrow()
        throw(ArgumentError(
            "generation context length exceeds the host integer range",
        ))
    end
    limit = max_prompt_tokens === nothing ? available :
        _strict_host_int(max_prompt_tokens, "max_prompt_tokens")
    0 < limit <= available || throw(ArgumentError(
        "max_prompt_tokens must be in " *
        "1:(session.context_tokens - max_new_tokens)",
    ))
    return (; max_new_tokens=requested, max_prompt_tokens=limit)
end

"""
    generate_hf_text!(session, input; chat=true, ...)

Text/chat convenience wrapper around `generate_hf_qwen3_bf16!`. A string in
chat mode is treated as one user message; a message collection can carry
system and retained user/assistant turns.
"""
function generate_hf_text!(
    session::HFQwen3BF16Session,
    input;
    chat::Bool=true,
    enable_thinking::Bool=false,
    max_new_tokens=512,
    max_prompt_tokens=nothing,
    kwargs...,
)
    options = _qwen3_text_generation_options(
        session,
        max_new_tokens,
        max_prompt_tokens,
    )
    if chat
        messages = input isa AbstractString ?
            [(role="user", content=String(input))] : input
        fitted = fit_qwen3_chat_context(
            session,
            messages;
            max_prompt_tokens=options.max_prompt_tokens,
            enable_thinking,
        )
        generated = generate_hf_qwen3_bf16!(
            session,
            fitted.prompt_ids;
            max_new_tokens=options.max_new_tokens,
            kwargs...,
        )
        return merge(generated, (;
            prompt=fitted.prompt,
            messages=fitted.messages,
            dropped_messages=fitted.dropped_messages,
        ))
    end
    input isa AbstractString || throw(ArgumentError(
        "raw text generation requires a string input",
    ))
    prompt = String(input)
    prompt_ids = encode(session.tokenizer, prompt; add_special_tokens=false)
    length(prompt_ids) <= options.max_prompt_tokens || throw(ArgumentError(
        "raw prompt exceeds max_prompt_tokens",
    ))
    generated = generate_hf_qwen3_bf16!(
        session,
        prompt_ids;
        max_new_tokens=options.max_new_tokens,
        kwargs...,
    )
    return merge(generated, (; prompt, dropped_messages=0))
end
