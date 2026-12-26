using Test
using BFloat16s: BFloat16
using JSON3
import HTTP
using SHA: sha256
import Reactant
using LifeAI:
    HFQwen3BF16XLASession,
    Qwen3XLAWindowPlan,
    generate_hf_qwen3_bf16_xla!,
    load_hf_qwen3_bf16_xla_session,
    load_hf_qwen3_compact_bundle,
    load_hf_qwen3_compact_model,
    load_hf_qwen3_model,
    open_safetensors_reader,
    plan_qwen3_xla_window,
    qwen3_xla_key_positions,
    qwen3_xla_pad_prompt,
    read_safetensors_tensor

isdefined(@__MODULE__, :repository_test_asset) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "repository_test_assets.jl"))

isdefined(@__MODULE__, :_qwen3_tiny_model_fixture_dir) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tiny_model_fixture.jl"))

isdefined(@__MODULE__, :write_qwen3_tokenizer_fixture) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "qwen3_tokenizer_fixture.jl"))

function _qwen3_xla_captured_error(thunk)
    try
        thunk()
    catch error
        return error
    end
    error("expected Qwen3 XLA planning call to fail")
end

struct _Qwen3XLACallbackDouble{F}
    callback::F
end

(double::_Qwen3XLACallbackDouble)(arguments...) =
    double.callback(arguments...)

mutable struct _Qwen3XLATokenizerDouble
    eos_ids::Vector{Int}
end

mutable struct _Qwen3XLAGenerationConfigDouble
    temperature::Float32
    top_k::Int
    top_p::Float32
end

function _qwen3_xla_session_double_fields(
    compiled_prefill,
    compiled_decode;
    strategy=:greedy,
    context_tokens=16,
    prefill_chunk_tokens=8,
    sample_top_k=strategy === :device_sample ? 5 : 0,
    position=7,
)
    model = (;
        vocab_size=16,
        num_layers=2,
        head_dim=2,
        num_kv_heads=1,
        max_seq_len=context_tokens,
    )
    cache_shape = (model.head_dim, model.num_kv_heads, context_tokens, 1)
    key_caches = ntuple(_ -> zeros(BFloat16, cache_shape), model.num_layers)
    value_caches = ntuple(_ -> zeros(BFloat16, cache_shape), model.num_layers)
    return (;
        model,
        parameters=(; callback_double=true),
        tokenizer=_Qwen3XLATokenizerDouble([15, 16]),
        generation_config=_Qwen3XLAGenerationConfigDouble(1.0f0, 1, 1.0f0),
        cos_table=zeros(BFloat16, model.head_dim ÷ 2, context_tokens),
        sin_table=zeros(BFloat16, model.head_dim ÷ 2, context_tokens),
        key_caches,
        value_caches,
        compiled_prefill,
        compiled_decode,
        strategy,
        context_tokens,
        prefill_chunk_tokens,
        sample_top_k,
        position,
        load_metrics=(; callback_double=true),
    )
end

function _qwen3_xla_session_double(
    compiled_prefill,
    compiled_decode;
    options...,
)
    return HFQwen3BF16XLASession(;
        _qwen3_xla_session_double_fields(
            compiled_prefill,
            compiled_decode;
            options...,
        )...,
    )
end

@testset "exact XLA 4K window planning" begin
    plan = plan_qwen3_xla_window(3584, 512)
    @test plan.context_tokens == 4096
    @test plan.prompt_bucket_tokens == 3584
    @test plan.left_padding_tokens == 0
    @test plan.sequence_tokens == 4096
    @test plan.cache_tokens == 4095

    padded = plan_qwen3_xla_window(
        17,
        4;
        context_tokens=64,
        chunk_tokens=16,
    )
    @test padded.prompt_bucket_tokens == 32
    @test padded.left_padding_tokens == 15
    @test qwen3_xla_pad_prompt(collect(2:18), padded; pad_token_id=7) ==
        vcat(fill(7, 15), collect(2:18))
    key_positions = qwen3_xla_key_positions(padded)
    @test key_positions[1:15] == fill(typemax(Int32), 15)
    @test key_positions[16:end] == Int32.(16:64)

    normalized = plan_qwen3_xla_window(
        Int32(17),
        Int128(4);
        context_tokens=big(64),
        chunk_tokens=Int16(16),
    )
    @test all(
        getfield(normalized, field) isa Int
        for field in fieldnames(typeof(normalized))
    )
    @test normalized == padded

    direct = Qwen3XLAWindowPlan(
        big(64),
        Int32(17),
        Int128(4),
        Int16(16),
    )
    @test direct == padded
    @test all(
        getfield(direct, field) isa Int
        for field in fieldnames(typeof(direct))
    )
    compatible = Qwen3XLAWindowPlan(
        Int32(64),
        Int16(17),
        big(4),
        UInt8(16),
        Int128(32),
        UInt8(15),
        Int32(21),
        big(35),
    )
    @test compatible == padded

    canonical_fields = (64, 17, 4, 16, 32, 15, 21, 35)
    for field in 5:8
        inconsistent = Base.setindex(
            canonical_fields,
            canonical_fields[field] + 1,
            field,
        )
        @test_throws ArgumentError Qwen3XLAWindowPlan(inconsistent...)
    end

    too_large = big(typemax(Int)) + 1
    for field in 1:4, invalid_value in (true, 1.0, too_large)
        invalid = Base.setindex(canonical_fields[1:4], invalid_value, field)
        @test_throws ArgumentError Qwen3XLAWindowPlan(invalid...)
    end
    for field in 5:8, invalid_value in (true, 1.0, too_large)
        invalid = Base.setindex(canonical_fields, invalid_value, field)
        @test_throws ArgumentError Qwen3XLAWindowPlan(invalid...)
    end
    @test Qwen3XLAWindowPlan(typemax(Int32), 1, 1, 1).context_tokens ==
        typemax(Int32)
    @test_throws ArgumentError Qwen3XLAWindowPlan(
        Int(typemax(Int32)) + 1,
        1,
        1,
        1,
    )
    @test Qwen3XLAWindowPlan(5, 1, 1, 2).prompt_bucket_tokens == 2

    small = plan_qwen3_xla_window(
        1,
        1;
        context_tokens=4,
        chunk_tokens=2,
    )
    wide_prompt = qwen3_xla_pad_prompt(
        Int128[2],
        small;
        pad_token_id=big(3),
    )
    @test wide_prompt == [3, 2]
    @test eltype(wide_prompt) === Int
    @test_throws ArgumentError qwen3_xla_pad_prompt(Bool[true], small)
    @test_throws ArgumentError qwen3_xla_pad_prompt(
        [2],
        small;
        pad_token_id=true,
    )
    @test_throws ArgumentError qwen3_xla_pad_prompt(BigInt[too_large], small)
    @test_throws ArgumentError qwen3_xla_pad_prompt(
        [2],
        small;
        pad_token_id=too_large,
    )

    boolean_cases = (
        (
            label="prompt_tokens",
            thunk=() -> plan_qwen3_xla_window(
                true,
                1;
                context_tokens=4,
                chunk_tokens=1,
            ),
        ),
        (
            label="max_new_tokens",
            thunk=() -> plan_qwen3_xla_window(
                1,
                true;
                context_tokens=4,
                chunk_tokens=1,
            ),
        ),
        (
            label="context_tokens",
            thunk=() -> plan_qwen3_xla_window(
                1,
                1;
                context_tokens=true,
                chunk_tokens=1,
            ),
        ),
        (
            label="chunk_tokens",
            thunk=() -> plan_qwen3_xla_window(
                1,
                1;
                context_tokens=4,
                chunk_tokens=true,
            ),
        ),
    )
    for case in boolean_cases
        failure = _qwen3_xla_captured_error(case.thunk)
        @test failure isa ArgumentError
        @test occursin(
            "$(case.label) must be an integer",
            sprint(showerror, failure),
        )
    end

    @test_throws ArgumentError plan_qwen3_xla_window(too_large, 1)
    @test_throws ArgumentError plan_qwen3_xla_window(1, too_large)
    @test_throws ArgumentError plan_qwen3_xla_window(
        1,
        1;
        context_tokens=too_large,
    )
    @test_throws ArgumentError plan_qwen3_xla_window(
        1,
        1;
        context_tokens=4,
        chunk_tokens=too_large,
    )

    @test_throws ArgumentError plan_qwen3_xla_window(0, 1)
    @test_throws ArgumentError plan_qwen3_xla_window(1, 0)
    @test_throws ArgumentError plan_qwen3_xla_window(3584, 513)
    @test_throws ArgumentError plan_qwen3_xla_window(3585, 512)
    @test_throws ArgumentError plan_qwen3_xla_window(
        49,
        15;
        context_tokens=64,
        chunk_tokens=16,
    )
    @test_throws ArgumentError plan_qwen3_xla_window(
        1,
        1;
        context_tokens=typemax(Int),
    )
end

@testset "compact Qwen3 bundle requests fail before tokenizer I/O" begin
    mktempdir() do directory
        too_large = big(typemax(Int)) + 1
        cases = (
            (
                "max_seq_len must be an integer",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    max_seq_len=true,
                ),
            ),
            (
                "max_seq_len must be positive",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    max_seq_len=0,
                ),
            ),
            (
                "max_seq_len is outside the host integer range",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    max_seq_len=too_large,
                ),
            ),
            (
                "variant must be a symbol or string",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    variant=true,
                ),
            ),
            (
                "unknown Qwen3 dense variant",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    variant=:not_qwen3,
                ),
            ),
            (
                "weight_dtype must be Float32 or BFloat16",
                () -> load_hf_qwen3_compact_bundle(
                    directory;
                    weight_dtype=Float64,
                ),
            ),
        )
        for (needle, request) in cases
            failure = _qwen3_xla_captured_error(request)
            @test failure isa ArgumentError
            @test occursin(needle, sprint(showerror, failure))
            @test !occursin("tokenizer", sprint(showerror, failure))
        end

        io_failure = _qwen3_xla_captured_error() do
            load_hf_qwen3_compact_bundle(
                directory;
                max_seq_len=big(8),
                weight_dtype=BFloat16,
            )
        end
        @test io_failure isa ArgumentError
        @test occursin(
            "required Qwen3 tokenizer file does not exist",
            sprint(showerror, io_failure),
        )
    end
end

@testset "XLA session options fail before bundle and device I/O" begin
    mktempdir() do directory
        too_large = big(typemax(Int)) + 1
        cases = (
            (
                "XLA strategy must be",
                (; strategy=:invalid),
            ),
            (
                "context_tokens must be an integer",
                (; context_tokens=true),
            ),
            (
                "context_tokens is outside the host integer range",
                (; context_tokens=too_large),
            ),
            (
                "context_tokens must be positive",
                (; context_tokens=0),
            ),
            (
                "context_tokens must fit in Int32 device positions",
                (; context_tokens=big(typemax(Int32)) + 1),
            ),
            (
                "prefill_chunk_tokens must be an integer",
                (; context_tokens=8, prefill_chunk_tokens=true),
            ),
            (
                "prefill_chunk_tokens is outside the host integer range",
                (; context_tokens=8, prefill_chunk_tokens=too_large),
            ),
            (
                "prefill_chunk_tokens must be in 1:context_tokens",
                (; context_tokens=8, prefill_chunk_tokens=0),
            ),
            (
                "context_tokens must be divisible by prefill_chunk_tokens",
                (; context_tokens=8, prefill_chunk_tokens=3),
            ),
            (
                "sample_top_k only applies",
                (; context_tokens=8, prefill_chunk_tokens=2, sample_top_k=1),
            ),
            (
                "sample_top_k must be an integer",
                (; context_tokens=8, prefill_chunk_tokens=2,
                    strategy=:device_sample, sample_top_k=true),
            ),
            (
                "sample_top_k is outside the host integer range",
                (; context_tokens=8, prefill_chunk_tokens=2,
                    strategy=:device_sample, sample_top_k=too_large),
            ),
            (
                "sample_top_k must be positive",
                (; context_tokens=8, prefill_chunk_tokens=2,
                    strategy=:device_sample, sample_top_k=0),
            ),
        )
        for (needle, options) in cases
            failure = _qwen3_xla_captured_error() do
                load_hf_qwen3_bf16_xla_session(directory; options...)
            end
            @test failure isa ArgumentError
            @test occursin(needle, sprint(showerror, failure))
            @test !occursin("tokenizer", sprint(showerror, failure))
        end

        io_failure = _qwen3_xla_captured_error() do
            load_hf_qwen3_bf16_xla_session(
                directory;
                context_tokens=Int32(8),
                prefill_chunk_tokens=big(2),
            )
        end
        @test io_failure isa ArgumentError
        @test occursin(
            "required Qwen3 tokenizer file",
            sprint(showerror, io_failure),
        )
    end
end

@testset "frozen Qwen3 XLA deployment hardware evidence is self-consistent" begin
    reference_path = repository_test_asset("qwen3_8b_cuda_greedy_reference.json")
    report_path = repository_test_asset("qwen3_8b_4090d_bf16_xla_daily.json")
    trace_path = repository_test_asset(
        "qwen3_8b_4090d_bf16_xla_daily_nvidia_smi.csv",
    )
    reference_sha =
        "83f62afbbb470b695b6990a3b86a8860407a37874354d6b039e1ce19917e2747"
    report_sha =
        "075dc76a023a8143213f640bfb354d6e38c10b5747b5ef3e8c7e6baeb1c730dc"
    trace_sha =
        "72fd3fe80b56647714604a85499a3a9d8e5833412f7a50864d8ea1aa6588b586"
    profile_sha =
        "0638eecce7864d261770c8af1698575f055cf3149d6e5d70605c7cf35dbb8d01"

    @test bytes2hex(sha256(read(reference_path))) == reference_sha
    reference = JSON3.read(read(reference_path, String))
    @test Int(reference["schema_version"]) == 2
    @test Set(String(case["name"]) for case in reference["cases"]) ==
        Set((
            "single_chunk_64",
            "left_padded_65",
            "full_prompt_3584",
        ))
    @test sum(
        Int(case["generated_tokens"]) for case in reference["cases"]
    ) == 96
    @test all(
        !haskey(case, "elapsed_seconds") for case in reference["cases"]
    )

    @test bytes2hex(sha256(read(report_path))) == report_sha
    report = JSON3.read(read(report_path, String))
    @test Bool(report["closed"])
    @test String(report["reference_sha256"]) == reference_sha
    @test String(report["profile_sha256"]) == profile_sha
    @test Int(report["acceptance"]["cuda_bf16_parity_match_tokens"]) == 96
    @test Int(report["acceptance"]["cuda_bf16_parity_expected_tokens"]) == 96
    @test Int(report["acceptance"]["full_window_sequence_tokens"]) == 4096
    @test Int(report["acceptance"]["full_window_cache_tokens"]) == 4095
    passed_fields = [
        Bool(value)
        for (key, value) in pairs(report["acceptance"])
        if endswith(String(key), "_passed")
    ]
    @test !isempty(passed_fields)
    @test all(passed_fields)

    @test bytes2hex(sha256(read(trace_path))) == trace_sha
    trace_lines = readlines(trace_path)
    @test length(trace_lines) == Int(report["physical_trace"]["samples"])
    trace_minimum_free = minimum(trace_lines) do line
        fields = strip.(split(line, ','))
        parse(Int, fields[3]) * 1024^2
    end
    @test trace_minimum_free ==
        Int(report["physical_trace"]["minimum_free_bytes"])
    @test String(report["physical_trace"]["sha256"]) == trace_sha
    @test trace_minimum_free >=
        Int(report["acceptance"]["physical_minimum_free_limit_bytes"])
end

@testset "streamed compact tree is one-transfer ready" begin
    mktempdir() do directory
        _qwen3_tiny_model_fixture_dir(directory; tie=false)
        reader = open_safetensors_reader(directory)
        embedding = read_safetensors_tensor(
            reader,
            "model.embed_tokens.weight";
            target_dtype=BFloat16,
        )
        @test eltype(embedding) === BFloat16
        @test_throws ArgumentError read_safetensors_tensor(
            reader,
            "model.embed_tokens.weight";
            target_dtype=Float16,
        )

        ordinary = load_hf_qwen3_model(
            directory;
            max_seq_len=16,
            weight_dtype=BFloat16,
        )
        streamed = load_hf_qwen3_compact_model(
            directory;
            max_seq_len=16,
            weight_dtype=BFloat16,
        )
        expected = LifeAI._bf16a_compact_parameters(ordinary.parameters)
        @test streamed.parameter_layout === :compact_packed
        @test streamed.parameters == expected
        @test LifeAI._qwen3_xla_tensor_leaves(streamed.parameters) ==
            8 * streamed.model.num_layers + 3
        @test LifeAI._qwen3_xla_tensor_bytes(streamed.parameters) ==
            LifeAI._qwen3_xla_tensor_bytes(ordinary.parameters)

        for block in values(streamed.parameters.blocks)
            @test hasproperty(block, :qkv_weight)
            @test hasproperty(block, :gate_up_weight)
            @test !hasproperty(block.attn, :q_proj)
            @test !hasproperty(block.attn, :k_proj)
            @test !hasproperty(block.attn, :v_proj)
            @test !hasproperty(block.mlp, :gate_proj)
            @test !hasproperty(block.mlp, :up_proj)
        end
    end
end

@testset "fixed chunk packed prefill matches full packed prefill" begin
    mktempdir() do directory
        _qwen3_tiny_model_fixture_dir(directory; tie=false)
        loaded = load_hf_qwen3_compact_model(
            directory;
            max_seq_len=16,
            weight_dtype=BFloat16,
        )
        model = loaded.model
        parameters = loaded.parameters
        rope = first(values(model.blocks.layers)).attn.rope
        cos_table = BFloat16.(rope.cos_cache)
        sin_table = BFloat16.(rope.sin_cache)
        cache_shape = (
            model.head_dim,
            model.num_kv_heads,
            model.max_seq_len,
            1,
        )
        chunk_keys = Tuple(
            zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
        )
        chunk_values = Tuple(
            zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
        )
        tokens = reshape(collect(2:9), :, 1)
        position = Int32[0]
        key_positions = Int32.(collect(1:model.max_seq_len))
        logits = nothing
        for columns in (1:4, 5:8)
            logits, position = LifeAI._bf16a_static_prefill_chunk_core(
                model,
                parameters,
                tokens[columns, :],
                chunk_keys,
                chunk_values,
                position,
                cos_table,
                sin_table,
                key_positions,
            )
        end

        full_keys = Tuple(
            zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
        )
        full_values = Tuple(
            zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
        )
        full_logits = LifeAI._bf16a_static_prefill(
            model,
            parameters,
            tokens,
            full_keys,
            full_values,
            cos_table,
            sin_table,
            LifeAI._bf16a_causal_mask(8, 8),
        )
        @test logits == full_logits[:, end:end, :]
        @test position == Int32[8]
        for layer in 1:model.num_layers
            @test chunk_keys[layer][:, :, 1:8, :] ==
                full_keys[layer][:, :, 1:8, :]
            @test chunk_values[layer][:, :, 1:8, :] ==
                full_values[layer][:, :, 1:8, :]
        end

        # Left-padding cache entries are masked, so their arbitrary token id
        # cannot change the real prompt's final logits.
        function padded_logits(pad_token_id)
            keys = Tuple(
                zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
            )
            values = Tuple(
                zeros(BFloat16, cache_shape) for _ in 1:model.num_layers
            )
            padded_plan = plan_qwen3_xla_window(
                5,
                1;
                context_tokens=16,
                chunk_tokens=8,
            )
            padded_tokens = qwen3_xla_pad_prompt(
                vec(tokens[1:5, :]),
                padded_plan;
                pad_token_id,
            )
            result, _ = LifeAI._bf16a_static_prefill_chunk_core(
                model,
                parameters,
                reshape(padded_tokens, :, 1),
                keys,
                values,
                Int32[0],
                cos_table,
                sin_table,
                qwen3_xla_key_positions(padded_plan),
            )
            return result
        end
        @test padded_logits(1) == padded_logits(19)
    end
end

@testset "XLA deployment source enforces a single parameter-tree transfer" begin
    source = read(joinpath(
        LIFEAI_REPO_ROOT,
        "src",
        "generation",
        "qwen3_xla_deployment.jl",
    ), String)
    @test length(collect(eachmatch(
        r"Reactant\.to_rarray\(host_parameters\)",
        source,
    ))) == 1
    @test !occursin("to_rarray(loaded.parameters)", source)
    @test occursin("original_parameter_tree_constructed=false", source)
    @test occursin("device_parameter_tree_count=1", source)
end

function _qwen3_xla_deployment_script_source(name::AbstractString)
    return read(joinpath(LIFEAI_REPO_ROOT, "scripts", name), String)
end

function _qwen3_xla_deployment_required_match(pattern::Regex, source::AbstractString)
    result = match(pattern, source)
    @test result !== nothing
    return result
end

function _qwen3_xla_deployment_last_match(pattern::Regex, source::AbstractString)
    result = nothing
    for candidate in eachmatch(pattern, source)
        result = candidate
    end
    return result
end

@testset "XLA CLI acceptance contract is fail-closed" begin
    benchmark = _qwen3_xla_deployment_script_source(
        "benchmark_qwen3_xla_deployment.jl",
    )
    chat = _qwen3_xla_deployment_script_source("run_qwen3_xla_chat.jl")

    function allocator_fraction_default(source)
        result = _qwen3_xla_deployment_required_match(
            r"""get\(\s*ENV,\s*"XLA_REACTANT_GPU_MEM_FRACTION",\s*"([^"]+)"\s*\)"""s,
            source,
        )
        return result === nothing ? nothing : only(result.captures)
    end
    @test allocator_fraction_default(benchmark) == "0.87"
    @test allocator_fraction_default(chat) == "0.87"

    pinned_reference = _qwen3_xla_deployment_required_match(
        r"""const\s+QWEN3_XLA_DEPLOYMENT_CUDA_REFERENCE_SHA256\s*=\s*"([0-9a-f]{64})"""s,
        benchmark,
    )
    @test pinned_reference !== nothing
    if pinned_reference !== nothing
        @test only(pinned_reference.captures) ==
            "83f62afbbb470b695b6990a3b86a8860407a37874354d6b039e1ce19917e2747"
    end
    @test occursin(
        r"reference_sha256\s*==\s*QWEN3_XLA_DEPLOYMENT_CUDA_REFERENCE_SHA256\s*\|\|\s*error"s,
        benchmark,
    )
    @test occursin(
        r"""Int\(reference\["schema_version"\]\)\s*==\s*2\s*\|\|\s*error"""s,
        benchmark,
    )

    frozen_cases = _qwen3_xla_deployment_required_match(
        r"Set\(keys\(reference_cases\)\)\s*==\s*Set\(\((.*?)\)\)\s*\|\|\s*error"s,
        benchmark,
    )
    @test frozen_cases !== nothing
    if frozen_cases !== nothing
        names = Set(
            match.captures[1]
            for match in eachmatch(
                r"\"([^\"]+)\"",
                only(frozen_cases.captures),
            )
        )
        @test names == Set((
            "single_chunk_64",
            "left_padded_65",
            "full_prompt_3584",
        ))
    end
    @test occursin(
        r"""Int\(case\["generated_tokens"\]\)\s*==\s*32"""s,
        benchmark,
    )
    @test occursin(
        r"""length\(case\["generated_ids_0_based"\]\)\s*==\s*32"""s,
        benchmark,
    )

    @test occursin(r"for\s+index\s+in\s+1:8", benchmark)
    @test occursin(
        r"steady_runs\s*=\s*short_runs\[2:end\]"s,
        benchmark,
    )
    @test occursin(
        r"median\(\s*\[run\.prefill_seconds\s+for\s+run\s+in\s+steady_runs\]\s*\)"s,
        benchmark,
    )
    @test occursin(
        r"median\(\s*\[run\.decode_tokens_per_second\s+for\s+run\s+in\s+steady_runs\]\s*\)"s,
        benchmark,
    )
    @test !occursin(
        r"steady_(?:prefill_seconds|decode_tps)\s*=\s*short_runs\[end\]"s,
        benchmark,
    )

    @test occursin("--loop-ms=200", benchmark)
    @test occursin(
        r"physical_monitor\s*=\s*run\(.*?wait\s*=\s*false"s,
        benchmark,
    )
    @test occursin(r"atexit\(stop_physical_monitor\)", benchmark)
    @test occursin(
        r"sample_interval_ms\s*=\s*200",
        benchmark,
    )
    @test occursin(
        r"minimum_physical_free\s*=\s*physical_trace\.minimum_free_bytes",
        benchmark,
    )
    @test occursin(
        r"allocator_minimum_free_limit_bytes\s*=\s*profile\.workspace_reserve_bytes",
        benchmark,
    )
    @test occursin(
        r"physical_minimum_free_limit_bytes\s*=\s*profile\.workspace_reserve_bytes",
        benchmark,
    )
    @test occursin(
        r"minimum_physical_free\s*>=\s*profile\.workspace_reserve_bytes",
        benchmark,
    )

    fail_closed = _qwen3_xla_deployment_last_match(
        r"closed\s*\|\|\s*error\s*\(",
        benchmark,
    )
    report_write = _qwen3_xla_deployment_last_match(r"JSON3\.pretty\(", benchmark)
    @test fail_closed !== nothing
    @test report_write !== nothing
    if fail_closed !== nothing && report_write !== nothing
        @test report_write.offset < fail_closed.offset
    end
end

@testset "XLA session construction is sealed behind a validated factory" begin
    prefill = _Qwen3XLACallbackDouble() do _...
        return Int[3], nothing
    end
    decode = _Qwen3XLACallbackDouble() do _...
        return Int[4], nothing
    end
    fields = _qwen3_xla_session_double_fields(prefill, decode)
    session = HFQwen3BF16XLASession(; fields...)
    @test session.compiled_prefill === prefill
    @test session.compiled_decode === decode
    @test session.key_caches === fields.key_caches
    @test session.value_caches === fields.value_caches
    @test (
        session.strategy,
        session.context_tokens,
        session.prefill_chunk_tokens,
        session.sample_top_k,
        session.position,
    ) == (:greedy, 16, 8, 0, 7)
    device_session = HFQwen3BF16XLASession(;
        merge(fields, (strategy=:device_sample, sample_top_k=5))...,
    )
    @test device_session.strategy === :device_sample
    @test device_session.sample_top_k == 5

    cache_view(parent, range) = reshape(
        view(parent, range),
        2,
        1,
        16,
        1,
    )
    rope_view(parent, range) = reshape(view(parent, range), 1, 16)

    disjoint_parent = zeros(BFloat16, 160)
    disjoint_fields = merge(fields, (;
        key_caches=(
            cache_view(disjoint_parent, 1:32),
            cache_view(disjoint_parent, 65:96),
        ),
        value_caches=(
            cache_view(disjoint_parent, 33:64),
            cache_view(disjoint_parent, 97:128),
        ),
        cos_table=rope_view(disjoint_parent, 129:144),
        sin_table=rope_view(disjoint_parent, 145:160),
    ))
    disjoint_session = HFQwen3BF16XLASession(; disjoint_fields...)
    @test disjoint_session.key_caches === disjoint_fields.key_caches
    disjoint_storage = (
        disjoint_fields.key_caches...,
        disjoint_fields.value_caches...,
        disjoint_fields.cos_table,
        disjoint_fields.sin_table,
    )
    @test all(
        !Base.mightalias(disjoint_storage[left], disjoint_storage[right])
        for left in eachindex(disjoint_storage)
        for right in (left + 1):length(disjoint_storage)
    )

    reactant_fields = merge(fields, (;
        key_caches=map(Reactant.to_rarray, fields.key_caches),
        value_caches=map(Reactant.to_rarray, fields.value_caches),
        cos_table=Reactant.to_rarray(fields.cos_table),
        sin_table=Reactant.to_rarray(fields.sin_table),
    ))
    reactant_session = HFQwen3BF16XLASession(; reactant_fields...)
    @test reactant_session.key_caches === reactant_fields.key_caches
    @test !Base.mightalias(
        reactant_session.key_caches[1],
        reactant_session.value_caches[1],
    )

    raw_fields = ntuple(
        index -> getfield(session, index),
        fieldcount(typeof(session)),
    )
    @test _qwen3_xla_captured_error() do
        HFQwen3BF16XLASession(raw_fields...)
    end isa MethodError
    @test _qwen3_xla_captured_error() do
        Core.apply_type(HFQwen3BF16XLASession, typeof(session.model))
    end isa TypeError

    within_layer_parent = zeros(BFloat16, 48)
    cross_layer_parent = zeros(BFloat16, 48)
    rope_parent = zeros(BFloat16, 24)
    rope_cache_parent = zeros(BFloat16, 48)
    invalid_cases = (
        (
            override=(strategy=:invalid,),
            message="strategy must be :greedy, :sample, or :device_sample",
        ),
        (
            override=(context_tokens=0,),
            message="context_tokens must be positive",
        ),
        (
            override=(context_tokens=Int(typemax(Int32)) + 1,),
            message="context_tokens must fit in Int32 device positions",
        ),
        (
            override=(prefill_chunk_tokens=0,),
            message="prefill_chunk_tokens must be in 1:context_tokens",
        ),
        (
            override=(prefill_chunk_tokens=6,),
            message="context_tokens must be divisible by prefill_chunk_tokens",
        ),
        (
            override=(sample_top_k=1,),
            message="sample_top_k must be zero unless strategy is :device_sample",
        ),
        (
            override=(strategy=:device_sample, sample_top_k=0,),
            message="sample_top_k must be in 1:model.vocab_size",
        ),
        (
            override=(strategy=:device_sample, sample_top_k=17,),
            message="sample_top_k must be in 1:model.vocab_size",
        ),
        (
            override=(position=-1,),
            message="position must be in 0:context_tokens",
        ),
        (
            override=(position=17,),
            message="position must be in 0:context_tokens",
        ),
        (
            override=(model=(;
                vocab_size=16,
                num_layers=2,
                head_dim=2,
                num_kv_heads=1,
            ),),
            message="model must expose a :max_seq_len field",
        ),
        (
            override=(model=merge(fields.model, (head_dim=1,)),),
            message="model head_dim must be even",
        ),
        (
            override=(tokenizer=(;),),
            message="tokenizer must expose an :eos_ids field",
        ),
        (
            override=(generation_config=(;
                temperature=1.0f0,
                top_k=1,
            ),),
            message="generation_config must expose a :top_p field",
        ),
        (
            override=(key_caches=collect(fields.key_caches),),
            message="key_caches must be a tuple",
        ),
        (
            override=(value_caches=(first(fields.value_caches),),),
            message="cache tuple lengths must match",
        ),
        (
            override=(
                key_caches=(first(fields.key_caches), first(fields.key_caches)),
            ),
            message="must use non-overlapping storage",
        ),
        (
            override=(;
                key_caches=(
                    cache_view(within_layer_parent, 1:32),
                    fields.key_caches[2],
                ),
                value_caches=(
                    cache_view(within_layer_parent, 17:48),
                    fields.value_caches[2],
                ),
            ),
            message="must use non-overlapping storage",
        ),
        (
            override=(key_caches=(
                cache_view(cross_layer_parent, 1:32),
                cache_view(cross_layer_parent, 17:48),
            ),),
            message="must use non-overlapping storage",
        ),
        (
            override=(;
                cos_table=rope_view(rope_parent, 1:16),
                sin_table=rope_view(rope_parent, 9:24),
            ),
            message="must use non-overlapping storage",
        ),
        (
            override=(;
                key_caches=(
                    cache_view(rope_cache_parent, 1:32),
                    fields.key_caches[2],
                ),
                cos_table=rope_view(rope_cache_parent, 17:32),
            ),
            message="must use non-overlapping storage",
        ),
        (
            override=(
                key_caches=(
                    zeros(BFloat16, 2, 1, 8, 1),
                    fields.key_caches[2],
                ),
            ),
            message="must have shape",
        ),
        (
            override=(
                value_caches=(
                    zeros(Float32, 2, 1, 16, 1),
                    fields.value_caches[2],
                ),
            ),
            message="must contain BFloat16 values",
        ),
    )
    for case in invalid_cases
        failure = _qwen3_xla_captured_error() do
            HFQwen3BF16XLASession(; merge(fields, case.override)...)
        end
        @test failure isa Union{ArgumentError,DimensionMismatch}
        @test occursin(case.message, sprint(showerror, failure))
    end
end

@testset "XLA request validation precedes device execution" begin
    prefill_reached = Ref(false)
    decode_reached = Ref(false)
    compiled_prefill = function (_...)
        prefill_reached[] = true
        error("compiled prefill must not run for invalid request metadata")
    end
    compiled_decode = function (_...)
        decode_reached[] = true
        error("compiled decode must not run for invalid request metadata")
    end
    session = _qwen3_xla_session_double(compiled_prefill, compiled_decode)

    too_large = big(typemax(Int)) + 1
    for invalid_prompt in (Bool[true, true], BigInt[2, too_large])
        failure = _qwen3_xla_captured_error() do
            generate_hf_qwen3_bf16_xla!(
                session,
                invalid_prompt;
                max_new_tokens=1,
                stop_token_ids=Int[],
            )
        end
        @test failure isa ArgumentError
        @test session.position == 7
        @test !prefill_reached[]
        @test !decode_reached[]
    end

    for invalid_stops in (Bool[true], BigInt[too_large])
        failure = _qwen3_xla_captured_error() do
            generate_hf_qwen3_bf16_xla!(
                session,
                [2, 3];
                max_new_tokens=1,
                stop_token_ids=invalid_stops,
            )
        end
        @test failure isa ArgumentError
        @test session.position == 7
        @test !prefill_reached[]
        @test !decode_reached[]
    end

    @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(
        session,
        [2, 3];
        max_new_tokens=1,
        pad_token_id=17,
        stop_token_ids=Int[],
    )
    @test session.position == 7
    @test !prefill_reached[]
    @test !decode_reached[]

    @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(
        session,
        [2, 3];
        max_new_tokens=1,
        pad_token_id=1,
        stop_token_ids=[17],
    )
    @test session.position == 7
    @test !prefill_reached[]
    @test !decode_reached[]

    sampled_session = _qwen3_xla_session_double(
        compiled_prefill,
        compiled_decode;
        strategy=:sample,
    )
    invalid_sampling_options = (
        (; allowed_token_sequences=[[2, 3]]),
        (; allowed_token_sequences=[[2]], allowed_token_ids=[2]),
        (; allowed_token_sequences=[[17]]),
        (; allowed_token_ids=(1, 17)),
        (; logit_bias=Dict(2 => -101)),
        (; presence_penalty=Inf),
        (; frequency_penalty=-2.1),
        (; sample_uniforms=[false]),
        (; sample_uniforms=[1.0]),
        (; min_p=NaN),
        (; min_p=1.1),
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
        failure = _qwen3_xla_captured_error() do
            generate_hf_qwen3_bf16_xla!(
                sampled_session,
                [2, 3];
                max_new_tokens=1,
                options...,
                stop_token_ids=Int[],
            )
        end
        @test failure isa ArgumentError
        @test sampled_session.position == 7
        @test !prefill_reached[]
        @test !decode_reached[]
    end
end

@testset "XLA session metadata mutations fail atomically" begin
    mutation_cases = (
        session -> (session.strategy = :invalid),
        session -> (session.context_tokens = 8),
        session -> (session.prefill_chunk_tokens = 4),
        session -> (session.sample_top_k = 1),
        session -> (session.position = 17),
        session -> (session.key_caches = reverse(session.key_caches)),
        session -> (session.value_caches = (
            session.value_caches[1],
            session.value_caches[1],
        )),
        session -> (session.tokenizer.eos_ids[1] = 14),
        session -> (session.generation_config.temperature = 0.5f0),
        session -> (session.generation_config.top_k = 2),
        session -> (session.generation_config.top_p = 0.9f0),
    )
    for mutate! in mutation_cases
        prefill_reached = Ref(false)
        decode_reached = Ref(false)
        compiled_prefill = function (_...)
            prefill_reached[] = true
            return Int[3], nothing
        end
        compiled_decode = function (_...)
            decode_reached[] = true
            return Int[4], nothing
        end
        session = _qwen3_xla_session_double(compiled_prefill, compiled_decode)
        key_snapshot = map(copy, session.key_caches)
        value_snapshot = map(copy, session.value_caches)
        mutate!(session)
        preserved_position = session.position
        failure = _qwen3_xla_captured_error() do
            generate_hf_qwen3_bf16_xla!(
                session,
                [2, 3];
                max_new_tokens=1,
            )
        end
        @test failure isa Union{ArgumentError,DimensionMismatch}
        @test session.position == preserved_position
        @test !prefill_reached[]
        @test !decode_reached[]
        @test all(
            session.key_caches[index] == key_snapshot[index]
            for index in eachindex(key_snapshot)
        )
        @test all(
            session.value_caches[index] == value_snapshot[index]
            for index in eachindex(value_snapshot)
        )
    end

    reset_prefill = _Qwen3XLACallbackDouble(_ -> error("must not prefill"))
    reset_decode = _Qwen3XLACallbackDouble(_ -> error("must not decode"))
    reset_session = _qwen3_xla_session_double(reset_prefill, reset_decode)
    reset_session.tokenizer.eos_ids[1] = 14
    reset_failure = _qwen3_xla_captured_error() do
        LifeAI.reset_hf_qwen3_bf16_xla_session!(reset_session)
    end
    @test reset_failure isa ArgumentError
    @test occursin(
        "tokenizer or generation metadata changed after compilation",
        sprint(showerror, reset_failure),
    )
    @test reset_session.position == 7

    callback_mutations = (
        (source=false, mutate=session -> (session.prefill_chunk_tokens = 1)),
        (source=true, mutate=session -> (
            session.generation_config.top_p = 0.9f0
        )),
    )
    for case in callback_mutations
        prefill_calls = Ref(0)
        decode_calls = Ref(0)
        compiled_prefill = _Qwen3XLACallbackDouble() do _...
            prefill_calls[] += 1
            return Int[3], nothing
        end
        compiled_decode = _Qwen3XLACallbackDouble() do _...
            decode_calls[] += 1
            return Int[4], nothing
        end
        callback_session = _qwen3_xla_session_double(
            compiled_prefill,
            compiled_decode;
            context_tokens=4,
            prefill_chunk_tokens=2,
            position=4,
        )
        key_snapshot = map(copy, callback_session.key_caches)
        value_snapshot = map(copy, callback_session.value_caches)
        callback_failure = _qwen3_xla_captured_error() do
            generate_hf_qwen3_bf16_xla!(
                callback_session,
                [2];
                max_new_tokens=2,
                stop_token_ids=Int[],
                on_token=_ -> case.mutate(callback_session),
            )
        end
        @test callback_failure isa ArgumentError
        if case.source
            @test occursin(
                "tokenizer or generation metadata changed after compilation",
                sprint(showerror, callback_failure),
            )
        end
        @test callback_session.position == 2
        @test prefill_calls[] == 1
        @test decode_calls[] == 0
        @test all(
            callback_session.key_caches[index] == key_snapshot[index]
            for index in eachindex(key_snapshot)
        )
        @test all(
            callback_session.value_caches[index] == value_snapshot[index]
            for index in eachindex(value_snapshot)
        )
    end
end

@testset "XLA generated tokens cross a strict scalar host boundary" begin
    for integer_type in (Int8, Int32, Int128, BigInt)
        token = LifeAI._qwen3_xla_host_token(integer_type[2], 16)
        @test token === 2
        @test token isa Int
    end

    too_large = big(typemax(Int)) + 1
    for invalid_output in (
        Bool[true],
        Float64[2.0],
        Char['\x02'],
        BigInt[too_large],
        Int[0],
        Int[17],
        Int[2, 3],
    )
        @test_throws ArgumentError LifeAI._qwen3_xla_host_token(
            invalid_output,
            16,
        )
    end
end

@testset "XLA host sampling excludes padding from repetition history" begin
    tokenizer = mktempdir() do dir
        write_qwen3_tokenizer_fixture(dir)
        LifeAI.load_hf_qwen3_tokenizer(dir; revision="repetition-test")
    end
    logits = fill(-1f0, LifeAI.vocab_size(tokenizer), 1, 1)
    logits[1:3] = Float32[3, 4, 2.25]
    forward(_...) = (logits, nothing)
    fields = _qwen3_xla_session_double_fields(forward, forward;
        strategy=:sample, prefill_chunk_tokens=2)
    model = merge(fields.model, (; vocab_size=LifeAI.vocab_size(tokenizer)))
    session = HFQwen3BF16XLASession(; fields..., tokenizer, model)
    run(; kwargs...) = generate_hf_qwen3_bf16_xla!(session, [2]; pad_token_id=1,
        max_new_tokens=3, top_k=1, sample_uniforms=zeros(3), kwargs...)
    @test run().generated_ids == [2, 2, 2]
    @test run(; repetition_penalty=2).generated_ids == [1, 3, 2]
    @test run(; repetition_penalty=2, repetition_window=1).generated_ids == [1, 2, 1]
    @test run(; repetition_penalty=2, penalize_prompt=false).generated_ids == [2, 1, 3]
    @test run(; presence_penalty=0.75).generated_ids == [2, 2, 2]
    @test run(; frequency_penalty=0.75).generated_ids == [2, 1, 2]
    @test run(; frequency_penalty=0.75, penalize_prompt=false).generated_ids == [2, 2, 1]
    @test run(; frequency_penalty=0.75, repetition_window=1).generated_ids == [2, 2, 2]
    # The first adjusted score for ID 2 is 4/2 + 0.75 + 0.5, above ID 1.
    boosted = run(; repetition_penalty=2, presence_penalty=-0.75,
        frequency_penalty=-0.5, top_logprobs=1)
    @test [t.top_logit for t in boosted.trace] == Float32[3.25, 3.75, 4.25]
    @test all(t -> t.presence_penalty === -0.75f0 && t.frequency_penalty === -0.5f0,
        boosted.trace)

    # Penalizing only the latest ID 2 ties IDs 1 and 2 on the first two
    # steps. Float32 conversion would round both draws to the same boundary.
    draws = [0.5, prevfloat(0.5), prevfloat(1.0)]
    replay = run(; top_k=2, presence_penalty=1, repetition_window=1,
        sample_uniforms=draws, top_logprobs=1)
    @test replay.generated_ids == [2, 1, 3]
    @test [t.sample_uniform for t in replay.trace] == draws
    @test all(t -> only(t.top_logprobs).token_id == 2, replay.trace)

    # The two allowed IDs have equal raw scores. A bias of one before
    # temperature moves the CDF boundary for ID 43 to 1 / (1 + exp(0.5)).
    restricted = run(; allowed_token_ids=(97, 43, 97), logit_bias=Dict(97 => 1),
        temperature=2, top_k=10, top_logprobs=1, sample_uniforms=[0.35, 0.39, 0.92])
    @test restricted.generated_ids == [43, 97, 97]
    for t in restricted.trace
        @test t.hf_token_id == t.token_id - 1
        @test t.second_token_id == 43 && t.second_hf_token_id == 42
        @test t.candidate_count == 2 && t.margin == 1
        @test only(t.top_logprobs).token_id == 2
        @test t.model_logprob ≈ -1 - log(sum(exp, Float64.(logits)))
    end
    # ID 2 wins with 4 / 2 + 1.25, but would lose if the bias came first.
    @test run(; repetition_penalty=2, logit_bias=Dict(2 => 1.25)).generated_ids == [2, 2, 2]
    sequences = [[66, 67], [66, 68, 69]]
    long = run(; allowed_token_sequences=sequences, logit_bias=Dict(68 => 2),
        top_logprobs=1)
    @test long.generated_ids == [66, 68, 69] && long.stop_reason === :sequence
    @test session.position == long.window_plan.prompt_bucket_tokens + 2
    @test all(t -> only(t.top_logprobs).token_id == 2, long.trace)
    fragments = String[]
    short = run(; allowed_token_sequences=sequences, logit_bias=Dict(67 => 2),
        on_token=_ -> fill!(first(sequences), 1), stop_strings="ABC",
        on_text=piece -> push!(fragments, piece))
    @test short.generated_ids == [66, 67] && short.stop_reason === :sequence
    @test join(fragments) == short.completion == "AB"
    @test session.position == short.window_plan.prompt_bucket_tokens + 1
    single = run(; allowed_token_sequences=[[66]])
    @test single.generated_ids == [66] && single.stop_reason === :sequence
    @test session.position == single.window_plan.prompt_bucket_tokens
    @test run(; allowed_token_sequences=[[66]], stop_token_ids=[66]).stop_reason === :eos
    @test run(; allowed_token_sequences=[[66]], on_text=_ -> :stop).stop_reason === :callback
    @test run(; allowed_token_sequences=[[66]], stop_strings="A").stop_reason === :stop_string
    @test_throws ArgumentError run(; allowed_token_sequences=[[66, 67]], stop_token_ids=[66])
    @test session.position == single.window_plan.prompt_bucket_tokens
    @test !hasproperty(run(), :trace)
    # A zero draw selects the lowest eligible ID. Token 1 has only exp(-1)
    # times the mass of token 2, so min_p=0.5 removes it on every step.
    @test run(; top_k=3).generated_ids == [1, 1, 1]
    filtered = run(; top_k=3, min_p=0.5, top_logprobs=1)
    @test filtered.generated_ids == [2, 2, 2]
    @test all(t -> t.min_p === 0.5f0 && t.candidate_count == 1, filtered.trace)
    @test !hasproperty(run(; min_p=0.5), :trace)
    scored = run(; repetition_penalty=2, top_logprobs=2)
    @test scored.generated_ids == [1, 3, 2]
    @test [t.step for t in scored.trace] == [1, 2, 3]
    for (t, id) in zip(scored.trace, scored.generated_ids)
        @test t.token_id == id
        @test t.model_logprob ≈ logits[id] - log(sum(exp, Float64.(logits)))
        @test [x.token_id for x in t.top_logprobs] == [2, 1]
        @test t.sampled_probability == 1
    end
    position = session.position
    @test_throws ArgumentError run(; top_logprobs=-1)
    @test session.position == position
    @test logits[1:3] == Float32[3, 4, 2.25]
    for strategy in (:greedy, :device_sample)
        other = _qwen3_xla_session_double(forward, forward; strategy)
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, allowed_token_sequences=[[2]])
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, allowed_token_ids=[1])
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, logit_bias=Dict(7 => 1))
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, min_p=0)
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, repetition_penalty=1.25)
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, presence_penalty=-0.25)
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, frequency_penalty=0.25)
        @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(other, [2];
            max_new_tokens=1, top_logprobs=0)
        @test other.position == fields.position
    end
end

@testset "XLA stops at the first complete UTF-8 character" begin
    tokenizer = mktempdir() do dir
        write_qwen3_tokenizer_fixture(dir)
        LifeAI.load_hf_qwen3_tokenizer(dir; revision="stream-test")
    end
    ids = LifeAI.encode(tokenizer, "你!"; add_special_tokens=false)
    @test length(ids) == 4
    remaining = copy(ids)
    next_token(_...) = (Int[popfirst!(remaining)], nothing)
    fields = _qwen3_xla_session_double_fields(next_token, next_token; prefill_chunk_tokens=2)
    model = merge(fields.model, (; vocab_size=LifeAI.vocab_size(tokenizer)))
    session = HFQwen3BF16XLASession(; fields..., tokenizer, model)
    @test_throws ArgumentError generate_hf_qwen3_bf16_xla!(
        session, [2]; max_new_tokens=4, on_text=42)
    @test session.position == fields.position
    seen = Int[]
    pieces = String[]
    result = generate_hf_qwen3_bf16_xla!(session, [2]; max_new_tokens=4,
        on_token=id -> (push!(seen, id); :stop),
        on_text=piece -> (push!(pieces, piece); :stop))
    @test result.generated_ids == seen == ids[1:3]
    @test pieces == [result.completion] == ["你"]
    @test result.stop_reason === :callback
    @test session.position == 4
    @test remaining == ids[4:4]
end

@testset "XLA text stop and HTTP options.stop agree" begin
    tokenizer = mktempdir() do dir
        write_qwen3_tokenizer_fixture(dir)
        LifeAI.load_hf_qwen3_tokenizer(dir; revision="stop-test")
    end
    ids = LifeAI.encode(tokenizer, "A你!B"; add_special_tokens=false)
    remaining = Int[]
    next_token(_...) = (Int[popfirst!(remaining)], nothing)
    fields = _qwen3_xla_session_double_fields(next_token, next_token; prefill_chunk_tokens=2)
    model = merge(fields.model, (; vocab_size=LifeAI.vocab_size(tokenizer)))
    session = HFQwen3BF16XLASession(; fields..., tokenizer, model)
    service = LifeAI.Qwen3XLAHTTPService(; loader=() -> session,
        context_tokens=16, prefill_chunk_tokens=2, max_new_tokens=length(ids))
    function request(stop, stream)
        body = JSON3.write((; model=service.model_id, prompt="hi", raw=true, stream,
            options=(; stop)))
        return LifeAI.qwen3_xla_http_handler(service,
            HTTP.Request("POST", "/api/generate", ["Content-Type" => "application/json"], body))
    end
    for invalid in ("你!", nothing, ["x", ""], [1], [false])
        response = request(invalid, true)
        @test response.status == 400
        @test JSON3.read(String(response.body)).code == "invalid_stop"
    end
    @test session.position == fields.position
    for stream in (true, false)
        append!(empty!(remaining), ids)
        response = request(["你!"], stream)
        @test response.status == 200
        messages = JSON3.read.(split(chomp(String(response.body)), '\n'))
        @test [msg.response for msg in messages] == (stream ? ["A", ""] : ["A"])
        @test last(messages).done && last(messages).done_reason == "stop"
        @test last(messages).eval_count == length(ids) - 1
        @test remaining == [last(ids)]
        @test session.position == 2 + length(ids) - 2
    end
end

@testset "XLA callbacks observe committed cache positions" begin
    prefill_calls = Ref(0)
    decode_calls = Ref(0)
    compiled_prefill = function (_...)
        prefill_calls[] += 1
        return Int[3], nothing
    end
    compiled_decode = function (_...)
        decode_calls[] += 1
        return Int[4], nothing
    end
    make_session() = _qwen3_xla_session_double(
        compiled_prefill,
        compiled_decode;
        context_tokens=4,
        prefill_chunk_tokens=2,
        position=4,
    )

    first_session = make_session()
    first_tokens = Int[]
    first_positions = Int[]
    first_failure = _qwen3_xla_captured_error() do
        generate_hf_qwen3_bf16_xla!(
            first_session,
            [2];
            max_new_tokens=2,
            stop_token_ids=Int[],
            on_token=function (token_id)
                push!(first_tokens, token_id)
                push!(first_positions, first_session.position)
                error("injected first-token callback failure")
            end,
        )
    end
    @test first_failure isa ErrorException
    @test first_tokens == [3]
    @test first_positions == [2]
    @test first_session.position == 2
    @test prefill_calls[] == 1
    @test decode_calls[] == 0

    prefill_calls[] = 0
    decode_calls[] = 0
    second_session = make_session()
    second_tokens = Int[]
    second_positions = Int[]
    second_failure = _qwen3_xla_captured_error() do
        generate_hf_qwen3_bf16_xla!(
            second_session,
            [2];
            max_new_tokens=2,
            stop_token_ids=Int[],
            on_token=function (token_id)
                push!(second_tokens, token_id)
                push!(second_positions, second_session.position)
                length(second_tokens) == 2 &&
                    error("injected second-token callback failure")
            end,
        )
    end
    @test second_failure isa ErrorException
    @test second_tokens == [3, 4]
    @test second_positions == [2, 3]
    @test second_session.position == 3
    @test prefill_calls[] == 1
    @test decode_calls[] == 1
    @test all(token -> token isa Int, second_tokens)
end
