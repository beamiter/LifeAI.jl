using Test
using BFloat16s: BFloat16
using JSON3
using Lux
using Random: Xoshiro
import LifeAI
using LifeAI:
    GPTModel,
    Qwen3DeploymentProfile,
    decode_hf_qwen3_bf16!,
    fit_qwen3_chat_context,
    generate_hf_qwen3_bf16!,
    generate_hf_text!,
    hf_generation_config,
    hf_qwen3_bf16_accel_forward,
    init_hf_qwen3_bf16_session,
    load_hf_qwen3_bf16_session,
    load_hf_qwen3_tokenizer,
    load_qwen3_deployment_profile,
    prefill_hf_qwen3_bf16!,
    prepare_hf_qwen3_bf16_scoring,
    qwen3_dense_spec,
    qwen3_kv_cache_bytes,
    reset_hf_qwen3_bf16_session!,
    score_hf_continuations,
    score_hf_qwen3_bf16!,
    verify_qwen3_deployment_assets

isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))
isdefined(@__MODULE__, :LIFEAI_REPO_ROOT) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "repository_test_assets.jl"))

const _QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH = joinpath(
    LIFEAI_REPO_ROOT,
    "configs",
    "deployment",
    "qwen3_8b_4090d_bf16_daily.json",
)

function _qwen3_deployment_captured_error(thunk)
    try
        thunk()
    catch error
        return error
    end
    error("expected Qwen3 deployment call to fail")
end

function _qwen3_dense_session_state(session)
    return (;
        position=session.position,
        cache_layers=Tuple(
            (keys=copy(cache.keys), values=copy(cache.values))
            for cache in session.caches
        ),
    )
end

struct _InterruptingQwen3JSONPath <: AbstractString end
Base.read(::_InterruptingQwen3JSONPath, ::Type{String}) =
    throw(InterruptException())

function _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=128)
    write_qwen3_tokenizer_fixture(directory)
    tokenizer = load_hf_qwen3_tokenizer(directory; revision="qwen3_cuda_deployment-test")
    model = GPTModel(
        263,
        8,
        4,
        2;
        num_kv_heads=2,
        head_dim=4,
        mlp_hidden_dim=12,
        use_bias=false,
        lm_head_bias=false,
        is_causal=true,
        use_rope=true,
        use_qk_norm=true,
        qk_norm_epsilon=1.0f-6,
        max_seq_len,
        rope_theta=1_000_000.0,
        rope_style=:rotate_half,
        norm_epsilon=1.0f-6,
        norm_type=:rmsnorm,
        mlp_type=:swiglu,
        tie_embeddings=false,
    )
    parameters = Lux.fmap(
        value -> value isa AbstractArray ? BFloat16.(value) : value,
        Lux.initialparameters(Xoshiro(19), model),
    )
    return (;
        model,
        parameters,
        tokenizer,
        generation_config=hf_generation_config(tokenizer),
    )
end

@testset "4090D profile and exact context budget" begin
    @test_throws InterruptException LifeAI._qwen3_json_object(
        _InterruptingQwen3JSONPath(),
        "test JSON",
    )
    profile = load_qwen3_deployment_profile(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH)
    @test profile.schema_version == 1
    @test profile.variant === :qwen3_8b
    @test profile.context_tokens == 4096
    @test profile.max_prompt_tokens == 3584
    @test profile.max_new_tokens == 512
    @test profile.prefill_chunk_tokens == 64
    @test profile.prefill_reclaim_interval_chunks == 1
    @test profile.decode_reclaim_interval_tokens == 8
    @test profile.strategy === :sample
    @test !profile.enable_thinking
    @test profile.workspace_reserve_bytes == 5 * 1024^3
    @test profile.asset_manifest == "qwen3_8b_frozen_assets.json"

    qwen8 = qwen3_dense_spec(:qwen3_8b)
    qwen14 = qwen3_dense_spec(:qwen3_14b)
    @test qwen3_kv_cache_bytes(qwen8, 1024) == 150_994_944
    @test qwen3_kv_cache_bytes(qwen8, 4096) == 603_979_776
    @test qwen3_kv_cache_bytes(qwen14, 1024) == 167_772_160
    @test qwen3_kv_cache_bytes(qwen14, 4096) == 671_088_640
    @test qwen3_kv_cache_bytes(qwen8, 0) == 0
    @test qwen3_kv_cache_bytes(qwen8, 16; batch_size=2, dtype_bytes=4) ==
        4 * qwen3_kv_cache_bytes(qwen8, 16)
    narrow_bytes = qwen3_kv_cache_bytes(
        qwen8,
        Int32(16);
        batch_size=Int128(2),
        dtype_bytes=big(4),
    )
    @test narrow_bytes isa Int
    @test narrow_bytes == qwen3_kv_cache_bytes(
        qwen8,
        16;
        batch_size=2,
        dtype_bytes=4,
    )
    @test_throws ArgumentError qwen3_kv_cache_bytes(qwen8, -1)
    @test_throws ArgumentError qwen3_kv_cache_bytes(qwen8, typemax(Int))
    too_large = big(typemax(Int)) + 1
    for invalid_context in (true, too_large)
        @test_throws ArgumentError qwen3_kv_cache_bytes(qwen8, invalid_context)
    end
    for invalid_batch in (true, too_large)
        @test_throws ArgumentError qwen3_kv_cache_bytes(
            qwen8,
            16;
            batch_size=invalid_batch,
        )
    end
    for invalid_dtype in (true, too_large)
        @test_throws ArgumentError qwen3_kv_cache_bytes(
            qwen8,
            16;
            dtype_bytes=invalid_dtype,
        )
    end
    @test_throws ArgumentError qwen3_kv_cache_bytes(
        (; num_layers=true, head_dim=128, num_kv_heads=8),
        16,
    )
    @test_throws ArgumentError qwen3_kv_cache_bytes(
        (; num_layers=36, head_dim=too_large, num_kv_heads=8),
        16,
    )
    @test_throws ArgumentError qwen3_kv_cache_bytes(
        qwen8,
        16;
        batch_size=typemax(Int),
    )
    @test_throws ArgumentError qwen3_kv_cache_bytes(
        qwen8,
        16;
        dtype_bytes=typemax(Int),
    )

    mktempdir() do directory
        object = JSON3.read(read(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH, String), Dict{String,Any})
        object["surprise"] = true
        invalid = joinpath(directory, "unknown.json")
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        write(invalid, "[]")
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        profile_json = read(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH, String)
        duplicate_profile = replace(
            profile_json,
            "\"schema_version\": 1," =>
                "\"schema_version\": 2,\n  \"schema_version\": 1,";
            count=1,
        )
        write(invalid, duplicate_profile)
        duplicate_failure = _qwen3_deployment_captured_error() do
            load_qwen3_deployment_profile(invalid)
        end
        @test duplicate_failure isa ArgumentError
        @test sprint(showerror, duplicate_failure) ==
            "ArgumentError: duplicate Qwen3 deployment profile field(s): schema_version"

        object = JSON3.read(read(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH, String), Dict{String,Any})
        object["enable_thinking"] = 1
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        object["enable_thinking"] = false
        object["prefill_chunk_tokens"] = 5000
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        object["prefill_chunk_tokens"] = 64
        object["prefill_reclaim_interval_chunks"] = 0
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        object["prefill_reclaim_interval_chunks"] = 1
        object["decode_reclaim_interval_tokens"] = 0
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        delete!(object, "surprise")
        object["decode_reclaim_interval_tokens"] = 8
        object["max_prompt_tokens"] = 4000
        invalid = joinpath(directory, "overflow.json")
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        object["max_prompt_tokens"] = 3584
        object["revision"] = "moving-target"
        invalid = joinpath(directory, "revision.json")
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)

        object = JSON3.read(read(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH, String), Dict{String,Any})
        object["context_tokens"] = typemax(Int)
        object["max_prompt_tokens"] = typemax(Int)
        object["max_new_tokens"] = 1
        invalid = joinpath(directory, "overflow-int.json")
        write(invalid, JSON3.write(object))
        @test_throws ArgumentError load_qwen3_deployment_profile(invalid)
    end

    mktempdir() do directory
        write(joinpath(directory, "hello.bin"), "hello")
        manifest = Dict(
            "schema_version" => 1,
            "model_id" => "Qwen/test",
            "revision" => "frozen",
            "files" => [Dict(
                "name" => "hello.bin",
                "size" => 5,
                "sha256" => "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
            )],
        )
        path = joinpath(directory, "assets.json")
        valid_manifest_json = JSON3.write(manifest)
        write(path, valid_manifest_json)
        report = verify_qwen3_deployment_assets(
            directory,
            path;
            model_id="Qwen/test",
            revision="frozen",
        )
        @test report.total_bytes == 5
        @test only(report.files).name == "hello.bin"
        io_failure = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_asset_io("synthetic asset I/O failed") do
                error("sentinel")
            end
        end
        @test io_failure isa ArgumentError
        @test sprint(showerror, io_failure) ==
            "ArgumentError: synthetic asset I/O failed: sentinel"
        @test_throws InterruptException LifeAI._qwen3_asset_io(
            "synthetic asset I/O interrupted",
        ) do
            throw(InterruptException())
        end
        missing_asset = joinpath(directory, "missing.bin")
        missing_size_error = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_asset_filesize(missing_asset)
        end
        @test missing_size_error isa ArgumentError
        @test occursin(
            "could not read model asset size",
            sprint(showerror, missing_size_error),
        )
        missing_hash_error = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_sha256_file(missing_asset)
        end
        @test missing_hash_error isa ArgumentError
        @test occursin(
            "could not hash model asset",
            sprint(showerror, missing_hash_error),
        )
        for (field, message) in (
            ("model_id", "asset manifest model_id must not be empty"),
            ("revision", "asset manifest revision must not be empty"),
        )
            original = manifest[field]
            manifest[field] = ""
            write(path, JSON3.write(manifest))
            failure = _qwen3_deployment_captured_error() do
                verify_qwen3_deployment_assets(directory, path)
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
            manifest[field] = original
        end
        write(path, valid_manifest_json)
        original_sha256 = manifest["files"][1]["sha256"]
        manifest["files"][1]["sha256"] = uppercase(original_sha256)
        write(path, JSON3.write(manifest))
        uppercase_report = verify_qwen3_deployment_assets(directory, path)
        @test only(uppercase_report.files).sha256 == original_sha256
        for invalid_sha256 in (
            original_sha256[1:63],
            original_sha256 * "0",
            original_sha256 * "\n",
            original_sha256 * " ",
            original_sha256[1:63] * "λ",
        )
            manifest["files"][1]["sha256"] = invalid_sha256
            write(path, JSON3.write(manifest))
            failure = _qwen3_deployment_captured_error() do
                verify_qwen3_deployment_assets(directory, path)
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) ==
                "ArgumentError: asset sha256 must contain exactly 64 hexadecimal digits"
        end
        manifest["files"][1]["sha256"] = original_sha256
        write(path, valid_manifest_json)
        @test LifeAI._qwen3_add_asset_bytes(0, 5) == 5
        @test LifeAI._qwen3_add_asset_bytes(typemax(Int) - 1, 1) ==
            typemax(Int)
        overflow_failure = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_add_asset_bytes(typemax(Int), 1)
        end
        @test overflow_failure isa ArgumentError
        @test sprint(showerror, overflow_failure) ==
            "ArgumentError: asset manifest total byte count exceeds the host integer range"
        substring_report = verify_qwen3_deployment_assets(
            directory,
            path;
            model_id=SubString("xQwen/test", 2),
            revision=SubString("xfrozen", 2),
        )
        @test substring_report.model_id == "Qwen/test"
        for (options, message) in (
            ((; model_id=Symbol("Qwen/test")), "model_id must be a string"),
            ((; model_id=true), "model_id must be a string"),
            ((; revision=:frozen), "revision must be a string"),
            ((; revision=true), "revision must be a string"),
        )
            failure = _qwen3_deployment_captured_error() do
                verify_qwen3_deployment_assets(
                    directory,
                    path;
                    options...,
                )
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end

        duplicate_manifests = (
            (
                replace(
                    valid_manifest_json,
                    "\"schema_version\":1" =>
                        "\"schema_version\":2,\"schema_version\":1";
                    count=1,
                ),
                "duplicate Qwen3 asset manifest field(s): schema_version",
            ),
            (
                replace(
                    valid_manifest_json,
                    "\"size\":5" => "\"size\":4,\"size\":5";
                    count=1,
                ),
                "duplicate asset file entry field(s): size",
            ),
        )
        for (payload, message) in duplicate_manifests
            write(path, payload)
            failure = _qwen3_deployment_captured_error() do
                verify_qwen3_deployment_assets(directory, path)
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
        write(path, valid_manifest_json)

        write(joinpath(directory, "model.safetensors"), "unverified")
        @test_throws ArgumentError verify_qwen3_deployment_assets(directory, path)
        rm(joinpath(directory, "model.safetensors"))

        manifest["files"][1]["size"] = 4
        write(path, JSON3.write(manifest))
        @test_throws ArgumentError verify_qwen3_deployment_assets(directory, path)
        manifest["files"][1]["size"] = 5
        manifest["files"][1]["name"] = "../hello.bin"
        write(path, JSON3.write(manifest))
        @test_throws ArgumentError verify_qwen3_deployment_assets(directory, path)
    end
end

@testset "Qwen3 deployment profile constructor is strict" begin
    loaded = load_qwen3_deployment_profile(_QWEN3_CUDA_DEPLOYMENT_PROFILE_PATH)
    base = ntuple(
        index -> getfield(loaded, index),
        fieldcount(Qwen3DeploymentProfile),
    )
    replace_field = (values, index, value) -> ntuple(
        current -> current == index ? value : values[current],
        length(values),
    )
    integer_fields = (
        1 => "schema_version",
        7 => "context_tokens",
        8 => "max_prompt_tokens",
        9 => "max_new_tokens",
        10 => "prefill_chunk_tokens",
        11 => "prefill_reclaim_interval_chunks",
        12 => "decode_reclaim_interval_tokens",
        16 => "top_k",
        18 => "minimum_gpu_bytes",
        19 => "workspace_reserve_bytes",
    )
    string_fields = (
        2 => "name",
        3 => "model_id",
        4 => "revision",
        20 => "asset_manifest",
    )
    symbol_fields = (5 => "variant", 6 => "weight_dtype", 14 => "strategy")

    normalized_values = ntuple(length(base)) do index
        if any(first(field) == index for field in integer_fields)
            big(base[index])
        elseif any(first(field) == index for field in string_fields)
            SubString("x$(base[index])", 2)
        elseif index in (15, 17)
            BigFloat(base[index])
        else
            base[index]
        end
    end
    normalized = Qwen3DeploymentProfile(normalized_values...)
    @test ntuple(index -> getfield(normalized, index), length(base)) == base
    @test all(
        getfield(normalized, index) isa Int for (index, _) in integer_fields
    )
    @test all(
        getfield(normalized, index) isa String for (index, _) in string_fields
    )
    @test normalized.temperature isa Float32
    @test normalized.top_p isa Float32

    too_large = big(typemax(Int)) + 1
    for (index, label) in integer_fields
        for (value, message) in (
            (true, "$label must be an integer"),
            (1.0, "$label must be an integer"),
            (too_large, "$label is outside the host integer range"),
        )
            failure = _qwen3_deployment_captured_error() do
                Qwen3DeploymentProfile(replace_field(base, index, value)...)
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    for (index, label) in string_fields
        failure = _qwen3_deployment_captured_error() do
            Qwen3DeploymentProfile(replace_field(base, index, Symbol(label))...)
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) ==
            "ArgumentError: $label must be a string"
    end
    for (index, label) in symbol_fields
        failure = _qwen3_deployment_captured_error() do
            Qwen3DeploymentProfile(replace_field(base, index, label)...)
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) ==
            "ArgumentError: $label must be a Symbol"
    end
    thinking_failure = _qwen3_deployment_captured_error() do
        Qwen3DeploymentProfile(replace_field(base, 13, 0)...)
    end
    @test thinking_failure isa ArgumentError
    @test sprint(showerror, thinking_failure) ==
        "ArgumentError: enable_thinking must be a boolean"

    for (index, label) in ((15, "temperature"), (17, "top_p"))
        for (value, message) in (
            (true, "$label must be a real number"),
            (
                big(10)^1000,
                "$label must be positive and finite at Float32 precision",
            ),
            (
                BigFloat("1e-1000"),
                "$label must be positive and finite at Float32 precision",
            ),
        )
            failure = _qwen3_deployment_captured_error() do
                Qwen3DeploymentProfile(replace_field(base, index, value)...)
            end
            @test failure isa ArgumentError
            @test sprint(showerror, failure) == "ArgumentError: $message"
        end
    end

    semantic_failures = (
        (1, 2, "unsupported Qwen3 deployment profile schema_version 2"),
        (2, "", "deployment profile name must not be empty"),
        (
            3,
            "wrong-model",
            "profile model_id does not match the frozen qwen3_8b spec",
        ),
        (
            4,
            "moving-target",
            "profile revision does not match the frozen qwen3_8b spec",
        ),
        (
            6,
            :f16,
            "the Week 19 deployment runtime currently requires weight_dtype=bf16",
        ),
        (14, :config, "strategy must be greedy or sample"),
        (16, 0, "top_k must be positive"),
        (17, 1.5, "top_p must be finite and in (0, 1]"),
        (
            17,
            nextfloat(1.0),
            "top_p must be finite and in (0, 1]",
        ),
        (19, -1, "workspace_reserve_bytes must be non-negative"),
        (20, "", "asset_manifest must not be empty"),
    )
    for (index, value, message) in semantic_failures
        failure = _qwen3_deployment_captured_error() do
            Qwen3DeploymentProfile(replace_field(base, index, value)...)
        end
        @test failure isa ArgumentError
        @test sprint(showerror, failure) == "ArgumentError: $message"
    end
end

@testset "dense session options fail before checkpoint I/O" begin
    mktempdir() do directory
        too_large = big(typemax(Int)) + 1
        cases = (
            (
                needle="context_tokens must be an integer",
                options=(; context_tokens=true, prefill_chunk_tokens=1),
            ),
            (
                needle="context_tokens is outside the host integer range",
                options=(; context_tokens=too_large, prefill_chunk_tokens=1),
            ),
            (
                needle="context_tokens must be positive",
                options=(; context_tokens=0, prefill_chunk_tokens=1),
            ),
            (
                needle="prefill_chunk_tokens must be an integer",
                options=(; context_tokens=8, prefill_chunk_tokens=true),
            ),
            (
                needle="prefill_chunk_tokens is outside the host integer range",
                options=(; context_tokens=8, prefill_chunk_tokens=too_large),
            ),
            (
                needle="prefill_chunk_tokens must be in 1:context_tokens",
                options=(; context_tokens=8, prefill_chunk_tokens=0),
            ),
            (
                needle="prefill_chunk_tokens must be in 1:context_tokens",
                options=(; context_tokens=8, prefill_chunk_tokens=9),
            ),
        )
        for case in cases
            failure = _qwen3_deployment_captured_error() do
                load_hf_qwen3_bf16_session(
                    directory;
                    case.options...,
                )
            end
            @test failure isa ArgumentError
            @test occursin(case.needle, sprint(showerror, failure))
            @test !occursin("tokenizer", sprint(showerror, failure))
        end

        variant_failure = _qwen3_deployment_captured_error() do
            load_hf_qwen3_bf16_session(
                directory;
                context_tokens=8,
                prefill_chunk_tokens=1,
                variant=:not_qwen3,
            )
        end
        @test variant_failure isa ArgumentError
        @test occursin(
            "unknown Qwen3 dense variant",
            sprint(showerror, variant_failure),
        )

        io_failure = _qwen3_deployment_captured_error() do
            load_hf_qwen3_bf16_session(
                directory;
                context_tokens=Int32(8),
                prefill_chunk_tokens=big(1),
            )
        end
        @test io_failure isa ArgumentError
        @test occursin(
            "required Qwen3 tokenizer file",
            sprint(showerror, io_failure),
        )
    end
end

@testset "chunked last-logit prefill and reusable static cache" begin
    mktempdir() do directory
        bundle = _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=32)
        @test_throws ArgumentError init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=true,
            prefill_chunk_tokens=1,
        )
        @test_throws ArgumentError init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=16,
            prefill_chunk_tokens=true,
        )
        @test_throws ArgumentError init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=big(typemax(Int)) + 1,
            prefill_chunk_tokens=1,
        )
        session = init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=16,
            prefill_chunk_tokens=3,
        )
        too_large = big(typemax(Int)) + 1
        session.position = 7
        for invalid_prompt in (Bool[true], BigInt[too_large])
            @test_throws ArgumentError prefill_hf_qwen3_bf16!(
                session,
                invalid_prompt,
            )
            @test session.position == 7
        end
        for integer_type in (Int8, Int32, Int128, BigInt)
            normalized_tokens = LifeAI._qwen3_session_token_vector(
                session,
                integer_type.([1, 2]),
            )
            @test normalized_tokens == [1, 2]
            @test eltype(normalized_tokens) === Int
        end
        reset_hf_qwen3_bf16_session!(session)
        tokens = [1, 5, 8, 3, 12]
        skipped = LifeAI._bf16a_forward_pass(
            session.model,
            session.parameters,
            reshape(tokens[1:3], :, 1),
            session.caches,
            session.cos_table,
            session.sin_table,
            LifeAI._bf16a_causal_mask(3, 3);
            start_pos=1,
            project_last_token_only=true,
            project_logits=false,
            capture_trace=false,
        )
        @test skipped.embedding === nothing
        @test skipped.block_outputs === nothing
        @test skipped.final_hidden === nothing
        @test skipped.logits === nothing

        baseline = hf_qwen3_bf16_accel_forward(
            bundle.model,
            bundle.parameters,
            reshape(tokens, :, 1);
            decode_token=[7],
            greedy_steps=4,
        )
        chunk_positions = Int[]
        logits = prefill_hf_qwen3_bf16!(
            session,
            tokens;
            on_chunk=position -> push!(chunk_positions, position),
        )
        @test logits == baseline.logits[:, end:end, :]
        @test chunk_positions == [3, 5]
        @test session.position == length(tokens)
        for invalid_token in (true, too_large)
            @test_throws ArgumentError decode_hf_qwen3_bf16!(
                session,
                invalid_token,
            )
            @test session.position == length(tokens)
        end
        @test decode_hf_qwen3_bf16!(session, Int128(7)) == baseline.decode_logits
        @test session.position == length(tokens) + 1

        pieces = String[]
        first_run = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=4,
            strategy=:greedy,
            stop_token_ids=Int[],
            on_token=token -> :stop,  # The existing ID callback is observational.
            on_text=piece -> push!(pieces, piece),
        )
        @test first_run.generated_ids == baseline.greedy_tokens
        @test join(pieces) == first_run.completion
        @test all(piece -> !isempty(piece) && isvalid(piece), pieces)
        @test !isempty(first_run.completion)
        marker = string(first(first_run.completion))
        filtered = generate_hf_qwen3_bf16!(session, tokens; max_new_tokens=4,
            strategy=:greedy, stop_token_ids=Int[], stop_strings=marker,
            top_logprobs=1,
            on_text=piece -> error("leaked stop string"))
        @test filtered.stop_reason === :stop_string
        @test isempty(filtered.completion)
        @test filtered.generated_ids == first_run.generated_ids[1:length(filtered.generated_ids)]
        @test [only(t.top_logprobs).token_id for t in filtered.trace] == filtered.generated_ids
        @test all(t -> t.model_logprob == only(t.top_logprobs).logprob, filtered.trace)
        @test session.position == length(tokens) + length(filtered.generated_ids) - 1
        @test length(first_run.trace) == 4
        @test first_run.stop_reason === :length
        @test first_run.prefill_seconds >= 0
        @test first_run.decode_seconds >= 0
        for strategy in (:greedy, :sample)
            penalized = generate_hf_qwen3_bf16!(session, tokens; strategy,
                max_new_tokens=4, stop_token_ids=Int[], top_k=1, top_p=1.0,
                repetition_penalty=1.25, repetition_window=1, penalize_prompt=false,
                top_logprobs=2)
            @test all(t -> length(t.top_logprobs) == 2 && isfinite(t.model_logprob), penalized.trace)
            @test penalized.generated_ids[1] == first_run.generated_ids[1]
            @test [t.penalized_count for t in penalized.trace] == [0, 1, 1, 1]
            @test all(t -> t.repetition_penalty === 1.25f0, penalized.trace)
            @test all(t -> !hasproperty(t, :frequency_penalty), penalized.trace)

            # Both controls must be owned before even the first prefill callback.
            allowed = [83, 83]
            bias = Dict(83 => 6f0)
            forced = generate_hf_qwen3_bf16!(session, tokens; strategy,
                max_new_tokens=3, stop_token_ids=Int[], top_logprobs=1,
                allowed_token_ids=allowed, logit_bias=bias, rng=Xoshiro(197),
                on_prefill_chunk=_ -> begin
                    fill!(allowed, 1)
                    bias[83] = -6f0
                end)
            @test allowed == [1, 1] && bias[83] == -6f0
            @test forced.generated_ids == [83, 83, 83]
            @test all(t -> t.second_token_id == 83 && t.margin == 0, forced.trace)
            @test first(forced.trace).top_logit == Float32(logits[83]) + 6f0
            @test first(forced.trace).top_logprobs == first(filtered.trace).top_logprobs

            # AB is a complete candidate, even while the stream is holding
            # both bytes for a possible ABC delimiter.
            sequences = [[66, 67], [66, 68, 69]]
            plan = LifeAI.prepare_hf_candidates(bundle, sequences)
            fragments = String[]
            constrained = generate_hf_qwen3_bf16!(session, tokens; strategy,
                max_new_tokens=4, allowed_token_sequences=sequences, top_k=1,
                logit_bias=Dict(67 => 100), stop_strings="ABC", rng=Xoshiro(198),
                on_prefill_chunk=_ -> fill!(first(sequences), 1),
                on_text=piece -> push!(fragments, piece))
            @test first(sequences) == [1, 1]
            @test constrained.generated_ids == [66, 67]
            @test constrained.stop_reason === :sequence
            @test join(fragments) == constrained.completion == "AB"
            @test session.position == length(tokens) + 1
            @test length(constrained.trace) == 2
            replay = generate_hf_qwen3_bf16!(session, tokens; strategy,
                max_new_tokens=4, allowed_token_sequences=plan, top_k=1,
                logit_bias=Dict(67 => 100), stop_strings="ABC", rng=Xoshiro(198))
            @test replay.generated_ids == constrained.generated_ids
            @test replay.trace == constrained.trace
            @test replay.stop_reason === :sequence
        end
        single = generate_hf_text!(session, "hi"; chat=false, strategy=:greedy,
            max_new_tokens=3, allowed_token_sequences=[[66]])
        @test single.generated_ids == [66] && single.stop_reason === :sequence
        @test session.position == length(single.prompt_ids)
        for (options, reason) in (((; stop_token_ids=[67]), :eos),
                                  ((; stop_strings="AB"), :stop_string),
                                  ((; on_text=s -> s == "B" ? :stop : nothing), :callback))
            result = generate_hf_qwen3_bf16!(session, tokens; max_new_tokens=2,
                strategy=:greedy, allowed_token_sequences=[[66, 67]], options...)
            @test result.generated_ids == [66, 67] && result.stop_reason === reason
        end
        # Count both copies of ID 5 for frequency, but only one for presence.
        prompt = [5, 5]
        adjusted = LifeAI._sampling_float32(vec(prefill_hf_qwen3_bf16!(session, prompt)))
        adjusted[5] += 1f0 + 2 * 1.5f0
        options = (; max_new_tokens=3, stop_token_ids=Int[],
            presence_penalty=-1, frequency_penalty=-1.5)
        greedy = generate_hf_qwen3_bf16!(session, prompt; strategy=:greedy, options...)
        sampled = generate_hf_qwen3_bf16!(session, prompt; strategy=:sample,
            top_k=1, rng=Xoshiro(196), options...)
        @test greedy.generated_ids == sampled.generated_ids
        for output in (greedy, sampled)
            @test first(output.trace).top_logit == maximum(adjusted)
            @test all(t -> t.presence_penalty === -1f0 &&
                t.frequency_penalty === -1.5f0, output.trace)
        end
        generation_prefill_positions = Int[]
        generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=1,
            strategy=:greedy,
            stop_token_ids=Int[],
            on_prefill_chunk=position -> push!(
                generation_prefill_positions,
                position,
            ),
        )
        @test generation_prefill_positions == [3, 5]

        callback_preflight_state = _qwen3_dense_session_state(session)
        for bad in ((; max_new_tokens=1), (; max_new_tokens=2, stop_token_ids=[66]),
                    (; max_new_tokens=0, allowed_token_ids=[66]),
                    (; max_new_tokens=0, allowed_token_sequences=[[66], [66, 67]]))
            @test_throws ArgumentError generate_hf_qwen3_bf16!(session, tokens;
                allowed_token_sequences=[[66, 67]], bad...,
                on_prefill_chunk=_ -> error("unexpected prefill"))
            @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        end
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:greedy, allowed_token_ids=Int[])
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:sample, logit_bias=Dict(0 => 1))
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:greedy, presence_penalty=true)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:sample, frequency_penalty=2.01)
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:greedy, min_p=0)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, strategy=:sample, min_p=true)
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, top_logprobs=false)
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, repetition_window=-1)
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=0, stop_strings=["ok", ""])
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session, tokens; max_new_tokens=1, on_text=(column, piece) -> nothing,
        )
        @test isequal(_qwen3_dense_session_state(session), callback_preflight_state)
        chunk_callback_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(
                session,
                tokens;
                on_chunk=42,
            )
        end
        @test chunk_callback_failure isa ArgumentError
        @test sprint(showerror, chunk_callback_failure) ==
            "ArgumentError: on_chunk must accept one integer argument"
        @test isequal(
            _qwen3_dense_session_state(session),
            callback_preflight_state,
        )

        token_callback_failure = _qwen3_deployment_captured_error() do
            generate_hf_qwen3_bf16!(
                session,
                tokens;
                max_new_tokens=1,
                strategy=:greedy,
                stop_token_ids=Int[],
                on_token=42,
            )
        end
        @test token_callback_failure isa ArgumentError
        @test sprint(showerror, token_callback_failure) ==
            "ArgumentError: on_token must accept one integer argument"
        @test isequal(
            _qwen3_dense_session_state(session),
            callback_preflight_state,
        )

        prefill_callback_failure = _qwen3_deployment_captured_error() do
            generate_hf_qwen3_bf16!(
                session,
                tokens;
                max_new_tokens=1,
                strategy=:greedy,
                stop_token_ids=Int[],
                on_prefill_chunk=42,
            )
        end
        @test prefill_callback_failure isa ArgumentError
        @test sprint(showerror, prefill_callback_failure) ==
            "ArgumentError: on_prefill_chunk must accept one integer argument"
        @test isequal(
            _qwen3_dense_session_state(session),
            callback_preflight_state,
        )

        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=typemax(Int),
        )
        full_context = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=session.context_tokens - length(tokens),
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test length(full_context.generated_ids) ==
            session.context_tokens - length(tokens)
        @test session.position == session.context_tokens - 1

        second_run = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=4,
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test second_run.generated_ids == first_run.generated_ids
        @test session.position == length(tokens) + 3

        eos_run = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=4,
            strategy=:greedy,
            stop_token_ids=[first(first_run.generated_ids)],
        )
        @test length(eos_run.generated_ids) == 1
        @test eos_run.stop_reason === :eos
        @test session.position == length(tokens)

        callback_ids = Int[]
        sampled = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=4,
            strategy=:sample,
            temperature=0.7,
            top_k=5,
            top_p=0.8,
            rng=Xoshiro(91),
            stop_token_ids=Int[],
            on_token=token -> push!(callback_ids, token),
        )
        sampled_repeat = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=4,
            strategy=:sample,
            temperature=0.7,
            top_k=5,
            top_p=0.8,
            rng=Xoshiro(91),
            stop_token_ids=Int[],
        )
        @test sampled.generated_ids == sampled_repeat.generated_ids
        @test callback_ids == sampled.generated_ids
        @test all(t -> !hasproperty(t, :min_p), sampled.trace)

        # This fixture resolves :config to :sample. Only tied maxima survive at 1.
        maxima = generate_hf_qwen3_bf16!(session, tokens; strategy=:config,
            top_k=5, top_p=1, min_p=1, top_logprobs=1, max_new_tokens=4,
            rng=Xoshiro(91), stop_token_ids=Int[])
        @test maxima.strategy === :sample
        @test length(maxima.trace) == 4
        for t in maxima.trace
            @test t.min_p === 1f0
            @test t.sampled_probability ≈ 1f0 / t.candidate_count
            @test t.model_logprob == only(t.top_logprobs).logprob
        end

        preserved_sampling_position = session.position
        invalid_sampling_options = (
            (; min_p=-0.1),
            (; temperature=true, top_k=5, top_p=0.8),
            (;
                temperature=big(floatmax(Float32)) * 2,
                top_k=5,
                top_p=0.8,
            ),
            (; temperature=0.7, top_k=true, top_p=0.8),
            (; temperature=0.7, top_k=too_large, top_p=0.8),
            (; temperature=0.7, top_k=5, top_p=true),
            (; temperature=0.7, top_k=5, top_p=big"1e-1000"),
        )
        for options in invalid_sampling_options
            @test_throws ArgumentError generate_hf_qwen3_bf16!(
                session,
                tokens;
                max_new_tokens=4,
                strategy=:sample,
                options...,
                stop_token_ids=Int[],
            )
            @test session.position == preserved_sampling_position
        end

        wide_sample = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=1,
            strategy=:sample,
            temperature=Float64(0.7),
            top_k=Int128(5),
            top_p=Float64(0.8),
            rng=Xoshiro(91),
            stop_token_ids=Int[],
        )
        @test length(wide_sample.generated_ids) == 1
        @test only(wide_sample.trace).temperature isa Float32
        @test only(wide_sample.trace).top_k === 5
        @test only(wide_sample.trace).top_p isa Float32

        preserved_position = session.position
        for invalid_stops in (Bool[true], BigInt[too_large])
            @test_throws ArgumentError generate_hf_qwen3_bf16!(
                session,
                tokens;
                max_new_tokens=0,
                stop_token_ids=invalid_stops,
            )
            @test session.position == preserved_position
        end
        for invalid_output in (true, too_large)
            @test_throws ArgumentError generate_hf_qwen3_bf16!(
                session,
                tokens;
                max_new_tokens=invalid_output,
                stop_token_ids=Int[],
            )
            @test session.position == preserved_position
        end
        output_preflight = _qwen3_deployment_captured_error() do
            generate_hf_qwen3_bf16!(
                session,
                nothing;
                max_new_tokens=true,
                stop_token_ids=Int[],
            )
        end
        @test output_preflight isa ArgumentError
        @test occursin(
            "max_new_tokens must be an integer",
            sprint(showerror, output_preflight),
        )
        @test session.position == preserved_position

        zero = generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=Int128(0),
            on_token=42,
            on_prefill_chunk=42,
        )
        @test isempty(zero.generated_ids)
        @test session.position == 0

        reset_hf_qwen3_bf16_session!(session)
        @test session.position == 0
        @test_throws ArgumentError decode_hf_qwen3_bf16!(session, 1)
        @test_throws ArgumentError prefill_hf_qwen3_bf16!(session, fill(1, 17))
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=12,
        )
        @test_throws ArgumentError generate_hf_qwen3_bf16!(
            session,
            tokens;
            max_new_tokens=1,
            strategy=:beam,
        )
    end
end

@testset "BF16 continuation scoring reuses only live cache prefixes" begin
    mktempdir() do directory
        bundle = _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=16)
        session = init_hf_qwen3_bf16_session(bundle; context_tokens=8, prefill_chunk_tokens=3)
        prompt = [1, 3, 5, 7, 9]
        paths = [[7, 9, 11, 13], [8, 9, 11], [7, 10, 12], [7],
                 [7, 9, 11, 13], [8, 9, 11, 12]]

        # Independent teacher forcing with a fresh prefill for each candidate.
        expected = map(paths) do path
            logits = prefill_hf_qwen3_bf16!(session, prompt)
            scores = Float64[]
            for (i, id) in enumerate(path)
                values = Float64.(LifeAI._sampling_float32(vec(logits)))
                values .-= maximum(values)
                push!(scores, values[id] - log(sum(exp, values)))
                i == length(path) || (logits = decode_hf_qwen3_bf16!(session, id))
            end
            scores
        end
        prefill_hf_qwen3_bf16!(session, prompt)
        next_logits = decode_hf_qwen3_bf16!(session, 23)
        for cache in session.caches
            fill!(cache.keys, BFloat16(NaN))
            fill!(cache.values, BFloat16(NaN))
        end
        scored = score_hf_qwen3_bf16!(session, Int32.(prompt), paths)
        @test scored.prompt_ids == prompt
        @test scored.ranking === :sum
        @test scored.best_index == argmax(sum.(expected))
        @test scored.decode_steps == 7
        @test length(scored.results) == length(paths)
        for (path, scores, result) in zip(paths, expected, scored.results)
            @test result.token_ids == path
            @test result.token_logprobs ≈ scores
            @test result.logprob ≈ sum(scores)
            @test result.mean_logprob ≈ sum(scores) / length(scores)
        end
        @test session.position == length(prompt)
        @test decode_hf_qwen3_bf16!(session, 23) == next_logits

        # Encoding "hi" together would merge across the prompt boundary.
        text = score_hf_qwen3_bf16!(session, "h", ["i", "i!", "i"]; ranking=:mean)
        @test text.prompt_ids == [105]
        @test [r.token_ids for r in text.results] == [[106], [106, 34], [106]]
        @test text.ranking === :mean && text.decode_steps == 1
        @test text.best_index == argmax([r.mean_logprob for r in text.results])
        @test session.position == 1

        # No cache slot is needed to score the last token of a path.
        full = fill(1, session.context_tokens)
        @test score_hf_qwen3_bf16!(session, full, [[2], [3]]).decode_steps == 0
        @test session.position == length(full)
        preserved = _qwen3_dense_session_state(session)
        for (tokens, candidates, ranking) in (
            (full, [[2, 3]], :sum), (prompt, [[2], fill(1, 5)], :mean),
            (Int[], [[1]], :sum), (Bool[true], [[1]], :sum),
            (prompt, [[1], [0]], :sum), (prompt, ["ok", ""], :mean),
            (prompt, [[1]], :invalid),
        )
            @test_throws ArgumentError score_hf_qwen3_bf16!(session, tokens, candidates; ranking)
            @test isequal(_qwen3_dense_session_state(session), preserved)
        end

        # A numerical failure after prefill invalidates the entire request.
        fill!(view(session.parameters.token_embedding.weight, :, 42), BFloat16(NaN))
        @test_throws ArgumentError score_hf_qwen3_bf16!(session, prompt, [[42, 2]])
        @test session.position == 0
        @test_throws ArgumentError decode_hf_qwen3_bf16!(session, 1)
    end
end

@testset "Prepared BF16 scoring owns its prompt cache" begin
    mktempdir() do directory
        bundle = _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=12)
        source = init_hf_qwen3_bf16_session(bundle; context_tokens=4, prefill_chunk_tokens=2)
        reference = init_hf_qwen3_bf16_session(bundle; context_tokens=12, prefill_chunk_tokens=3)
        prompt = [1, 3, 5, 7, 9]
        paths = [[4, 6, 7, 8, 9, 10, 11, 12], [7, 6, 9], [7, 6, 12], [7], [7, 6, 9]]
        other = [[7, 8], [4, 6, 3], [4, 6, 7, 1]]
        expected = score_hf_qwen3_bf16!(reference, prompt, paths)
        alternate = score_hf_qwen3_bf16!(reference, prompt, other; ranking=:mean)
        prefill_hf_qwen3_bf16!(reference, [2, 3])
        next_logits = decode_hf_qwen3_bf16!(reference, 11)

        # The private window can be larger than the source session. The
        # longest path here needs the model's final slot for its last prefix.
        prefill_hf_qwen3_bf16!(source, [2, 3])
        preserved = _qwen3_dense_session_state(source)
        input = Int32.(prompt)
        prepared = prepare_hf_qwen3_bf16_scoring(source, input;
            max_candidate_tokens=Int128(8), prefill_chunk_tokens=3)
        fill!(input, 2)
        first_batch = score_hf_continuations(prepared, paths)
        @test first_batch == expected
        top = LifeAI.top_hf_continuations(prepared, paths; k=3)
        @test top.indices == sortperm([row.logprob for row in expected.results]; rev=true)[1:3]
        @test top.results == expected.results[top.indices]
        @test top.decode_steps <= expected.decode_steps
        decision = LifeAI.decide_hf_continuation(prepared, paths)
        order = sortperm(expected.results; by=row -> row.logprob, rev=true)
        distinct = unique(i -> paths[i], order)[1:2]
        @test decision.indices == distinct
        @test decision.results == expected.results[distinct]
        @test decision.margin == only(LifeAI.continuation_consensus([expected]).margins)
        plan = LifeAI.prepare_hf_candidates(prepared, paths)
        @test score_hf_qwen3_bf16!(reference, prompt, plan) == expected
        @test score_hf_continuations(prepared, plan) == expected
        @test LifeAI.top_hf_continuations(prepared, plan; k=3) == top
        unique_top = LifeAI.top_hf_continuations(prepared, plan; k=2, distinct=true)
        @test unique_top.indices == decision.indices
        @test unique_top.results == decision.results
        @test unique_top.decode_steps == decision.decode_steps
        @test LifeAI.score_hf_continuations((prepared, prepared), plan) == [expected, expected]
        @test LifeAI.top_hf_continuations([prepared, prepared], paths; k=2, distinct=true) ==
            [unique_top, unique_top]
        @test LifeAI.decide_hf_continuation(prepared, plan) == decision
        fill!(first_batch.prompt_ids, 2)
        fill!(first(first_batch.results).token_logprobs, NaN)
        @test score_hf_continuations(prepared, other; ranking=:mean) == alternate
        @test score_hf_continuations(prepared, paths) == expected
        @test_throws ArgumentError score_hf_continuations(prepared, [fill(1, 9)])
        @test_throws ArgumentError score_hf_continuations(prepared, [[1], [0]])
        @test isequal(_qwen3_dense_session_state(source), preserved)
        @test decode_hf_qwen3_bf16!(source, 11) == next_logits
        prefill_hf_qwen3_bf16!(source, [4, 12, 9, 3])
        @test score_hf_continuations(prepared, paths) == expected

        # Poison a prompt-only embedding to detect a repeated prefill, then
        # trigger a failure after one decode. Neither can invalidate the root.
        weights = bundle.parameters.token_embedding.weight
        saved = weights[:, [5, 42]]
        try
            fill!(view(weights, :, 5), BFloat16(NaN))
            @test score_hf_continuations(prepared, paths) == expected
            fill!(view(weights, :, 42), BFloat16(NaN))
            @test_throws ArgumentError score_hf_continuations(prepared, [[7, 42, 1]])
            @test score_hf_continuations(prepared, other; ranking=:mean) == alternate
        finally
            weights[:, [5, 42]] = saved
        end
        @test score_hf_continuations(prepared, paths) == expected

        # A raw bundle can prepare a short string even with the default chunk size.
        text = prepare_hf_qwen3_bf16_scoring(bundle, "h"; max_candidate_tokens=2)
        labels = ["i", "i!", "i"]
        @test score_hf_continuations(text, labels) == score_hf_qwen3_bf16!(reference, "h", labels)
        replies = LifeAI.prepare_hf_candidates(bundle, labels)
        @test score_hf_qwen3_bf16!(reference, "h", replies; ranking=:mean) ==
              score_hf_continuations(text, labels; ranking=:mean)
        @test LifeAI.decide_hf_continuation(text, ["i", "i", "i!"]).indices == [1, 3]
        @test_throws ArgumentError LifeAI.decide_hf_continuation(text, ["i", "i"])
        full = prepare_hf_qwen3_bf16_scoring(bundle, fill(2, 12); max_candidate_tokens=1)
        @test score_hf_continuations(full, [[1], [2]]).decode_steps == 0
        @test_throws ArgumentError score_hf_continuations(full, [[1, 2]])

        preserved = _qwen3_dense_session_state(source)
        for invalid in (0, -1, true, 1.0, 9, big(typemax(Int)) + 1)
            @test_throws ArgumentError prepare_hf_qwen3_bf16_scoring(source, prompt;
                max_candidate_tokens=invalid)
        end
        for invalid in (0, -1, true, 1.0, big(typemax(Int)) + 1)
            @test_throws ArgumentError prepare_hf_qwen3_bf16_scoring(source, prompt;
                max_candidate_tokens=1, prefill_chunk_tokens=invalid)
        end
        for invalid in ("", Int[], [0], [264], Bool[true])
            @test_throws ArgumentError prepare_hf_qwen3_bf16_scoring(source, invalid;
                max_candidate_tokens=1)
        end
        @test isequal(_qwen3_dense_session_state(source), preserved)
        source.position = -1
        @test_throws ArgumentError prepare_hf_qwen3_bf16_scoring(source, prompt;
            max_candidate_tokens=1)
        @test source.position == -1
        push!(source.generation_config.eos_ids, 1)
        @test score_hf_continuations(prepared, paths) == expected
    end
end

@testset "dense session construction and mutable metadata stay sealed" begin
    mktempdir() do directory
        bundle = _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=32)
        mismatched_config = merge(
            bundle.generation_config,
            (; pad_id=bundle.generation_config.pad_id + 1),
        )
        config_failure = _qwen3_deployment_captured_error() do
            init_hf_qwen3_bf16_session(
                merge(bundle, (; generation_config=mismatched_config));
                context_tokens=16,
                prefill_chunk_tokens=3,
            )
        end
        @test config_failure isa ArgumentError
        @test occursin(
            "generation_config token ids must match the tokenizer metadata",
            sprint(showerror, config_failure),
        )

        custom_config = merge(bundle.generation_config, (;
            do_sample=false,
            temperature=0.5f0,
            top_k=bundle.generation_config.top_k + 1,
            top_p=0.9f0,
            transformers_version="custom-runtime",
        ))
        custom_session = init_hf_qwen3_bf16_session(
            merge(bundle, (; generation_config=custom_config));
            context_tokens=16,
            prefill_chunk_tokens=3,
        )
        @test custom_session.generation_config === custom_config

        wrong_embedding = zeros(
            BFloat16,
            bundle.model.d_model,
            bundle.model.vocab_size - 1,
        )
        parameter_failure = _qwen3_deployment_captured_error() do
            init_hf_qwen3_bf16_session(
                merge(bundle, (;
                    parameters=merge(
                        bundle.parameters,
                        (; token_embedding=(; weight=wrong_embedding)),
                    ),
                ));
                context_tokens=16,
                prefill_chunk_tokens=3,
            )
        end
        @test parameter_failure isa DimensionMismatch
        @test occursin(
            "token embedding weight must have shape",
            sprint(showerror, parameter_failure),
        )

        session = init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=16,
            prefill_chunk_tokens=3,
        )
        quantized_session = init_hf_qwen3_bf16_session(
            merge(bundle, (;
                parameters=LifeAI.quantize_bf16_parameters(
                    bundle.parameters;
                    scheme=:int8,
                ),
            ));
            context_tokens=16,
            prefill_chunk_tokens=3,
        )
        @test quantized_session.context_tokens == 16
        @test length(quantized_session.caches) == bundle.model.num_layers
        raw_fields = (
            session.model,
            session.parameters,
            session.tokenizer,
            session.generation_config,
            session.cos_table,
            session.sin_table,
            session.caches,
            session.position,
            session.context_tokens,
            session.prefill_chunk_tokens,
        )
        @test_throws MethodError LifeAI.HFQwen3BF16Session(raw_fields...)
        @test_throws MethodError typeof(session)(raw_fields...)

        cache_shape = (
            session.model.head_dim,
            session.model.num_kv_heads,
            session.context_tokens,
            1,
        )
        rope_shape = (session.model.head_dim ÷ 2, session.context_tokens)
        cache_elements = prod(cache_shape)
        rope_elements = prod(rope_shape)

        cross_layer_parent = zeros(
            BFloat16,
            cache_elements + cache_elements ÷ 2,
        )
        cross_layer_caches = copy(session.caches)
        cross_layer_caches[1] = LifeAI.BF16AStaticLayerCache(
            reshape(view(cross_layer_parent, 1:cache_elements), cache_shape),
            zeros(BFloat16, cache_shape),
        )
        cross_layer_caches[2] = LifeAI.BF16AStaticLayerCache(
            reshape(
                view(
                    cross_layer_parent,
                    (cache_elements ÷ 2 + 1):(cache_elements + cache_elements ÷ 2),
                ),
                cache_shape,
            ),
            zeros(BFloat16, cache_shape),
        )
        cross_layer_failure = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_validate_session_storage(
                session.model,
                session.parameters,
                session.cos_table,
                session.sin_table,
                cross_layer_caches,
                session.context_tokens,
            )
        end
        @test cross_layer_failure isa ArgumentError
        @test occursin(
            "must use non-overlapping storage",
            sprint(showerror, cross_layer_failure),
        )

        rope_cache_parent = zeros(BFloat16, cache_elements)
        rope_cache_caches = copy(session.caches)
        rope_cache_caches[1] = LifeAI.BF16AStaticLayerCache(
            reshape(view(rope_cache_parent, 1:cache_elements), cache_shape),
            zeros(BFloat16, cache_shape),
        )
        rope_cache_cos = reshape(
            view(rope_cache_parent, 1:rope_elements),
            rope_shape,
        )
        rope_cache_failure = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_validate_session_storage(
                session.model,
                session.parameters,
                rope_cache_cos,
                session.sin_table,
                rope_cache_caches,
                session.context_tokens,
            )
        end
        @test rope_cache_failure isa ArgumentError
        @test occursin(
            "must use non-overlapping storage",
            sprint(showerror, rope_cache_failure),
        )

        overlapping_rope_parent = zeros(
            BFloat16,
            rope_elements + rope_elements ÷ 2,
        )
        overlapping_cos = reshape(
            view(overlapping_rope_parent, 1:rope_elements),
            rope_shape,
        )
        overlapping_sin = reshape(
            view(
                overlapping_rope_parent,
                (rope_elements ÷ 2 + 1):(rope_elements + rope_elements ÷ 2),
            ),
            rope_shape,
        )
        rope_overlap_failure = _qwen3_deployment_captured_error() do
            LifeAI._qwen3_validate_session_storage(
                session.model,
                session.parameters,
                overlapping_cos,
                overlapping_sin,
                session.caches,
                session.context_tokens,
            )
        end
        @test rope_overlap_failure isa ArgumentError
        @test occursin(
            "must use non-overlapping storage",
            sprint(showerror, rope_overlap_failure),
        )

        disjoint_parent = zeros(
            BFloat16,
            2 * session.model.num_layers * cache_elements + 2 * rope_elements,
        )
        disjoint_storages = Any[]
        disjoint_caches = Any[]
        cursor = 0
        for _ in 1:session.model.num_layers
            keys = reshape(
                view(disjoint_parent, (cursor + 1):(cursor + cache_elements)),
                cache_shape,
            )
            cursor += cache_elements
            values = reshape(
                view(disjoint_parent, (cursor + 1):(cursor + cache_elements)),
                cache_shape,
            )
            cursor += cache_elements
            append!(disjoint_storages, (keys, values))
            push!(
                disjoint_caches,
                LifeAI.BF16AStaticLayerCache(keys, values),
            )
        end
        disjoint_cos = reshape(
            view(disjoint_parent, (cursor + 1):(cursor + rope_elements)),
            rope_shape,
        )
        cursor += rope_elements
        disjoint_sin = reshape(
            view(disjoint_parent, (cursor + 1):(cursor + rope_elements)),
            rope_shape,
        )
        append!(disjoint_storages, (disjoint_cos, disjoint_sin))
        @test cursor + rope_elements == length(disjoint_parent)
        @test all(
            !Base.mightalias(disjoint_storages[left], disjoint_storages[right])
            for left in 1:(length(disjoint_storages) - 1)
            for right in (left + 1):length(disjoint_storages)
        )
        @test LifeAI._qwen3_validate_session_storage(
            session.model,
            session.parameters,
            disjoint_cos,
            disjoint_sin,
            disjoint_caches,
            session.context_tokens,
        ) === nothing

        @test prefill_hf_qwen3_bf16!(session, [1, 5]) !== nothing
        @test session.position == 2

        session.position = -1
        preserved = _qwen3_dense_session_state(session)
        position_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(session, [1, 5])
        end
        @test position_failure isa ArgumentError
        @test occursin(
            "position must be in 0:context_tokens",
            sprint(showerror, position_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
        session.position = 2

        session.context_tokens = 15
        preserved = _qwen3_dense_session_state(session)
        context_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(session, [1, 5])
        end
        @test context_failure isa ArgumentError
        @test occursin(
            "context_tokens changed after initialization",
            sprint(showerror, context_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
        session.context_tokens = 16

        session.prefill_chunk_tokens = 0
        preserved = _qwen3_dense_session_state(session)
        chunk_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(session, [1, 5])
        end
        @test chunk_failure isa ArgumentError
        @test occursin(
            "prefill_chunk_tokens changed after initialization",
            sprint(showerror, chunk_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
        session.prefill_chunk_tokens = 3

        original_layer = session.caches[1]
        wrong_shape = (session.model.head_dim, session.model.num_kv_heads, 15, 1)
        session.caches[1] = LifeAI.BF16AStaticLayerCache(
            zeros(BFloat16, wrong_shape),
            zeros(BFloat16, wrong_shape),
        )
        preserved = _qwen3_dense_session_state(session)
        cache_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(session, [1, 5])
        end
        @test cache_failure isa DimensionMismatch
        @test occursin(
            "cache layer 1 key storage must have shape",
            sprint(showerror, cache_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
        session.caches[1] = original_layer

        overlapping_key_view = view(session.caches[2].keys, :, :, :, :)
        @test overlapping_key_view !== session.caches[2].keys
        @test Base.mightalias(overlapping_key_view, session.caches[2].keys)
        session.caches[1] = LifeAI.BF16AStaticLayerCache(
            overlapping_key_view,
            original_layer.values,
        )
        preserved = _qwen3_dense_session_state(session)
        reached_chunk = Ref(false)
        alias_mutation_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(
                session,
                [1, 5];
                on_chunk=_ -> (reached_chunk[] = true),
            )
        end
        @test alias_mutation_failure isa ArgumentError
        @test occursin(
            "cache layer source changed after initialization",
            sprint(showerror, alias_mutation_failure),
        )
        @test !reached_chunk[]
        @test isequal(_qwen3_dense_session_state(session), preserved)
        session.caches[1] = original_layer

        push!(session.generation_config.eos_ids, 1)
        preserved = _qwen3_dense_session_state(session)
        config_mutation_failure = _qwen3_deployment_captured_error() do
            prefill_hf_qwen3_bf16!(session, [1, 5])
        end
        @test config_mutation_failure isa ArgumentError
        @test occursin(
            "tokenizer/generation metadata changed after initialization",
            sprint(showerror, config_mutation_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
        pop!(session.generation_config.eos_ids)

        tokenizer_eos_snapshot = session.tokenizer.eos_ids
        original_tokenizer_eos = copy(tokenizer_eos_snapshot)
        tokenizer_eos_snapshot[1] = tokenizer_eos_snapshot[1] == 1 ? 2 : 1
        @test session.tokenizer.eos_ids == original_tokenizer_eos

        replacement_config = merge(
            session.generation_config,
            (; eos_ids=copy(session.generation_config.eos_ids)),
        )
        session.generation_config = replacement_config
        preserved = _qwen3_dense_session_state(session)
        source_failure = _qwen3_deployment_captured_error() do
            decode_hf_qwen3_bf16!(session, 7)
        end
        @test source_failure isa ArgumentError
        @test occursin(
            "session source changed after initialization",
            sprint(showerror, source_failure),
        )
        @test isequal(_qwen3_dense_session_state(session), preserved)
    end
end

@testset "daily chat history compaction preserves newest request" begin
    mktempdir() do directory
        bundle = _qwen3_cuda_deployment_tiny_bundle(directory; max_seq_len=256)
        session = init_hf_qwen3_bf16_session(
            bundle;
            context_tokens=256,
            prefill_chunk_tokens=8,
        )
        messages = [
            (role="system", content="S"),
            (role="user", content=repeat("old ", 12)),
            (role="assistant", content=repeat("answer ", 12)),
            (role="user", content="new"),
        ]
        full = fit_qwen3_chat_context(
            session,
            messages;
            max_prompt_tokens=255,
            enable_thinking=false,
        )
        wide_full = fit_qwen3_chat_context(
            session,
            messages;
            max_prompt_tokens=Int128(255),
            enable_thinking=false,
        )
        @test wide_full == full

        overflow_integer = big(typemax(Int)) + 1
        invalid_fit_limits = (
            (value=true, message="max_prompt_tokens must be an integer"),
            (value=255.0, message="max_prompt_tokens must be an integer"),
            (
                value=overflow_integer,
                message="max_prompt_tokens is outside the host integer range",
            ),
        )
        for case in invalid_fit_limits
            failure = _qwen3_deployment_captured_error() do
                fit_qwen3_chat_context(
                    session,
                    nothing;
                    max_prompt_tokens=case.value,
                )
            end
            @test failure isa ArgumentError
            @test occursin(case.message, sprint(showerror, failure))
            @test session.position == 0
        end

        fitted = fit_qwen3_chat_context(
            session,
            messages;
            max_prompt_tokens=50,
            enable_thinking=false,
        )
        @test full.dropped_messages == 0
        @test fitted.dropped_messages == 2
        @test first(fitted.messages) == first(messages)
        @test last(fitted.messages) == last(messages)
        @test length(fitted.prompt_ids) <= 50
        @test occursin("new", fitted.prompt)
        text_result = generate_hf_text!(
            session,
            "hi";
            chat=true,
            enable_thinking=false,
            max_prompt_tokens=240,
            max_new_tokens=2,
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test length(text_result.generated_ids) == 2
        @test occursin("<|im_start|>user", text_result.prompt)
        raw_result = generate_hf_text!(
            session,
            "hi";
            chat=false,
            max_prompt_tokens=240,
            max_new_tokens=1,
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test raw_result.prompt == "hi"
        @test raw_result.dropped_messages == 0

        preserved_position = session.position
        invalid_generation_budgets = (
            (
                options=(; max_new_tokens=true),
                message="max_new_tokens must be an integer",
            ),
            (
                options=(; max_new_tokens=1.0),
                message="max_new_tokens must be an integer",
            ),
            (
                options=(; max_new_tokens=overflow_integer),
                message="max_new_tokens is outside the host integer range",
            ),
            (
                options=(; max_new_tokens=typemin(Int)),
                message="max_new_tokens must be non-negative",
            ),
            (
                options=(; max_new_tokens=Int128(session.context_tokens)),
                message="max_new_tokens must be less than session.context_tokens",
            ),
            (
                options=(; max_new_tokens=1, max_prompt_tokens=true),
                message="max_prompt_tokens must be an integer",
            ),
            (
                options=(;
                    max_new_tokens=1,
                    max_prompt_tokens=overflow_integer,
                ),
                message="max_prompt_tokens is outside the host integer range",
            ),
            (
                options=(; max_new_tokens=1, max_prompt_tokens=0),
                message="max_prompt_tokens must be in",
            ),
            (
                options=(;
                    max_new_tokens=1,
                    max_prompt_tokens=session.context_tokens,
                ),
                message="max_prompt_tokens must be in",
            ),
        )
        for case in invalid_generation_budgets
            failure = _qwen3_deployment_captured_error() do
                generate_hf_text!(
                    session,
                    nothing;
                    chat=false,
                    strategy=:greedy,
                    stop_token_ids=Int[],
                    case.options...,
                )
            end
            @test failure isa ArgumentError
            @test occursin(case.message, sprint(showerror, failure))
            @test session.position == preserved_position
        end

        chat_budget_preflight = _qwen3_deployment_captured_error() do
            generate_hf_text!(
                session,
                nothing;
                chat=true,
                max_new_tokens=true,
            )
        end
        @test chat_budget_preflight isa ArgumentError
        @test occursin(
            "max_new_tokens must be an integer",
            sprint(showerror, chat_budget_preflight),
        )
        @test session.position == preserved_position

        explicit_wide_budget = generate_hf_text!(
            session,
            "hi";
            chat=false,
            max_new_tokens=Int128(0),
            max_prompt_tokens=big(session.context_tokens),
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test isempty(explicit_wide_budget.generated_ids)
        @test explicit_wide_budget.prompt == "hi"
        @test session.position == 0

        default_budget = generate_hf_text!(
            session,
            "hi";
            chat=false,
            max_new_tokens=Int32(0),
            strategy=:greedy,
            stop_token_ids=Int[],
        )
        @test isempty(default_budget.generated_ids)
        @test default_budget.prompt_ids == explicit_wide_budget.prompt_ids
        @test session.position == 0

        @test_throws ArgumentError fit_qwen3_chat_context(
            session,
            [(role="user", content=repeat("x", 80))];
            max_prompt_tokens=10,
        )
    end
end

@testset "interactive CLI avoids soft-scope history reassignment" begin
    script = read(
        joinpath(LIFEAI_REPO_ROOT, "scripts", "run_qwen3_cuda_chat.jl"),
        String,
    )
    @test !occursin("history = convert(", script)
    @test occursin(
        "empty!(history)\n    append!(history, result.messages)",
        script,
    )
    @test occursin("isempty(line) && eof(stdin) && break", script)
end
