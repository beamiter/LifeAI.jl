using BFloat16s: BFloat16
using LifeAI
using JSON3
using Test

isdefined(@__MODULE__, :qwen3_moe_historical_benchmark_source_status) ||
    include(joinpath(@__DIR__, "..", "..", "..", "support", "repository_test_assets.jl"))

const QWEN3_MOE_CHAPTER24_FIXTURE = joinpath(
    dirname(@__DIR__),
    "chapter24_qwen3_moe_architecture",
    "fixtures",
    "qwen3_moe_real_checkpoint",
    "config.json",
)
const QWEN3_MOE_TINY_OFFLOAD_FIXTURE = joinpath(
    dirname(dirname(QWEN3_MOE_CHAPTER24_FIXTURE)),
    "qwen3_moe_tiny_parity",
)

function _qwen3_offload_captured_error(thunk)
    try
        thunk()
    catch error
        return error
    end
    error("expected Qwen3 MoE offload call to fail")
end

function _qwen3_offload_session_state(session)
    return (;
        position=session.position,
        kv_cache=Tuple(
            (keys=copy(layer.keys), values=copy(layer.values))
            for layer in session.caches
        ),
        expert_cache=qwen3_moe_expert_cache_stats(session),
    )
end

function _qwen3_offload_atomic_failure(thunk, session)
    preserved = _qwen3_offload_session_state(session)
    failure = _qwen3_offload_captured_error(thunk)
    return (;
        failure,
        unchanged=isequal(_qwen3_offload_session_state(session), preserved),
    )
end

function _qwen3_offload_with_q_weight(block, weight)
    q_proj = merge(block.attn.q_proj, (; weight))
    attn = merge(block.attn, (; q_proj))
    return merge(block, (; attn))
end

@testset "Qwen3 MoE session options fail before checkpoint I/O" begin
    mktempdir() do directory
        too_large = big(typemax(Int)) + 1
        cases = (
            ("context_tokens must be an integer", (; context_tokens=true)),
            (
                "context_tokens is outside the host integer range",
                (; context_tokens=too_large),
            ),
            ("context_tokens must be positive", (; context_tokens=0)),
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
                "prefill_chunk_tokens must be in 1:context_tokens",
                (; context_tokens=8, prefill_chunk_tokens=9),
            ),
            (
                "expert_cache_budget_bytes must be an integer",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_budget_bytes=true),
            ),
            (
                "expert_cache_budget_bytes is outside the host integer range",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_budget_bytes=too_large),
            ),
            (
                "expert_cache_budget_bytes must be non-negative",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_budget_bytes=-1),
            ),
            (
                "expert_gc_interval_layers must be an integer",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_gc_interval_layers=true),
            ),
            (
                "expert_gc_interval_layers is outside the host integer range",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_gc_interval_layers=too_large),
            ),
            (
                "expert_gc_interval_layers must be non-negative",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_gc_interval_layers=-1),
            ),
            (
                "expert_read_workers must be an integer",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_read_workers=true),
            ),
            (
                "expert_read_workers is outside the host integer range",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_read_workers=too_large),
            ),
            (
                "expert_read_workers must be positive",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_read_workers=0),
            ),
            (
                "expert_cache_policy must be",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_policy=:bad),
            ),
            (
                "expert_cache_dispatch must be",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_dispatch=:bad),
            ),
            (
                "expert_read_mode must be",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_read_mode=:bad),
            ),
            (
                "expert_miss_pipeline must be",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_miss_pipeline=:bad),
            ),
            (
                "scattered expert cache dispatch requires a positive cache budget",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_cache_dispatch=:scattered),
            ),
            (
                "overlapped expert misses require a positive cache budget",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_miss_pipeline=:overlapped),
            ),
            (
                "pinned expert upload requires expert_miss_pipeline=:overlapped",
                (; context_tokens=8, prefill_chunk_tokens=1,
                    expert_pinned_upload=true),
            ),
        )
        for (needle, options) in cases
            failure = _qwen3_offload_captured_error() do
                load_hf_qwen3_moe_offload_session(
                    directory;
                    options...,
                )
            end
            @test failure isa ArgumentError
            message = sprint(showerror, failure)
            @test occursin(needle, message)
            @test !occursin("config.json", message)
        end

        io_failure = _qwen3_offload_captured_error() do
            load_hf_qwen3_moe_offload_session(
                directory;
                context_tokens=Int32(8),
                prefill_chunk_tokens=big(1),
                expert_cache_budget_bytes=Int128(0),
                expert_gc_interval_layers=Int16(0),
                expert_read_workers=big(1),
            )
        end
        @test io_failure isa ArgumentError
        @test occursin("JSON file does not exist", sprint(showerror, io_failure))
    end
end

@testset "Qwen3 MoE GPU offload contract" begin
    config = load_hf_qwen3_moe_config(
        QWEN3_MOE_CHAPTER24_FIXTURE;
        max_seq_len=40_960,
    )
    model = GPTModel(config)
    plan = qwen3_moe_offload_plan(model, 40_960)

    @test plan.context_tokens == 40_960
    @test plan.batch_size == 1
    @test plan.max_active_experts == 128
    @test plan.dtype_bytes == sizeof(BFloat16)
    @test plan.resident_parameter_bytes == 2_459_856_896
    @test plan.active_expert_layer_bytes == 1_207_959_552
    @test plan.kv_cache_bytes == 4_026_531_840
    @test plan.working_set_floor_bytes == 7_694_348_288
    @test plan.working_set_floor_bytes < 8 * 2^30

    @test_throws ArgumentError qwen3_moe_offload_plan(
        model,
        40_960;
        batch_size=2,
    )

    routed_floor = qwen3_moe_offload_plan(
        model,
        40_960;
        max_active_experts=model.experts_per_token,
    )
    @test model.experts_per_token == 8
    @test routed_floor.max_active_experts == 8
    @test routed_floor.active_expert_layer_bytes == 75_497_472
    @test routed_floor.working_set_floor_bytes == 6_561_886_208

    normalized_plan = qwen3_moe_offload_plan(
        model,
        Int32(1);
        batch_size=big(1),
        max_active_experts=Int128(model.experts_per_token),
        dtype_bytes=big(2),
    )
    @test normalized_plan.context_tokens isa Int
    @test normalized_plan.batch_size isa Int
    @test normalized_plan.max_active_experts isa Int
    @test normalized_plan.dtype_bytes isa Int

    too_large = big(typemax(Int)) + 1
    for invalid_context in (true, too_large)
        @test_throws ArgumentError qwen3_moe_offload_plan(
            model,
            invalid_context,
        )
    end
    for invalid_batch in (true, too_large)
        @test_throws ArgumentError qwen3_moe_offload_plan(
            model,
            1;
            batch_size=invalid_batch,
        )
    end
    for invalid_active in (true, too_large)
        failure = _qwen3_offload_captured_error() do
            qwen3_moe_offload_plan(
                model,
                1;
                max_active_experts=invalid_active,
            )
        end
        @test failure isa ArgumentError
        @test occursin(
            invalid_active isa Bool ?
                "max_active_experts must be an integer" :
                "max_active_experts is outside the host integer range",
            sprint(showerror, failure),
        )
    end
    for invalid_dtype in (true, too_large)
        @test_throws ArgumentError qwen3_moe_offload_plan(
            model,
            1;
            dtype_bytes=invalid_dtype,
        )
    end

    for routes in (
        Int8[5 2 8; 2 5 2],
        Int128[5 2 8; 2 5 2],
        BigInt[5 2 8; 2 5 2],
    )
        remapped = LifeAI._qwen3_local_expert_routes(routes, big(8))
        @test remapped.active_experts == [2, 5, 8]
        @test remapped.local_indices == Int32[2 1 3; 1 2 1]
        @test size(remapped.local_indices) == size(routes)
        @test eltype(remapped.local_indices) === Int32
    end

    invalid_routes = (
        Bool[true false],
        Matrix{Int}(undef, 0, 1),
        Int32[0 1],
        Int32[1 9],
        BigInt[big(typemax(Int)) + 1 1],
        BigInt[big(typemin(Int)) - 1 1],
    )
    for routes in invalid_routes
        @test_throws ArgumentError LifeAI._qwen3_local_expert_routes(routes, 8)
    end
    for invalid_expert_count in (
        true,
        0,
        -1,
        big(typemax(Int)) + 1,
    )
        @test_throws ArgumentError LifeAI._qwen3_local_expert_routes(
            Int8[1 2],
            invalid_expert_count,
        )
    end
    if typemax(Int) > typemax(Int32)
        sparse_large = LifeAI._qwen3_local_expert_routes(
            Int8[1 1],
            big(typemax(Int32)) + 1,
        )
        @test sparse_large.active_experts == [1]
        @test sparse_large.local_indices == Int32[1 1]
    end

    @test_throws ArgumentError qwen3_moe_offload_plan(model, 0)
    @test_throws ArgumentError qwen3_moe_offload_plan(
        model,
        40_960;
        max_active_experts=129,
    )
    @test_throws ArgumentError qwen3_moe_offload_plan(
        model,
        40_960;
        max_active_experts=model.experts_per_token - 1,
    )

    overflow_width = isqrt(typemax(Int)) + 1
    isodd(overflow_width) && (overflow_width += 1)
    @test_throws ArgumentError GPTModel(
        1,
        overflow_width,
        overflow_width ÷ 2,
        1;
        num_kv_heads=1,
        head_dim=2,
        mlp_hidden_dim=2,
        use_bias=false,
        lm_head_bias=false,
        use_rope=true,
        use_qk_norm=true,
        max_seq_len=1,
        rope_style=:rotate_half,
        norm_type=:rmsnorm,
        mlp_type=:qwen3_moe,
        num_experts=2,
        experts_per_token=1,
    )
    @test_throws ArgumentError qwen3_moe_offload_plan(
        model,
        1;
        dtype_bytes=typemax(Int),
    )
end

@testset "Qwen3 MoE offload chunked prefill and decode" begin
    session = load_hf_qwen3_moe_offload_session(
        QWEN3_MOE_TINY_OFFLOAD_FIXTURE;
        context_tokens=8,
        prefill_chunk_tokens=1,
        grouped_experts=false,
    )
    raw_fields = ntuple(
        index -> getfield(session, index),
        fieldcount(typeof(session)),
    )
    @test_throws MethodError HFQwen3MoEOffloadSession(raw_fields...)
    initial_storage_contract = getfield(session, :storage_contract)
    @test initial_storage_contract !== nothing
    contract_fields = ntuple(
        index -> getfield(initial_storage_contract, index),
        fieldcount(typeof(initial_storage_contract)),
    )
    @test_throws MethodError typeof(initial_storage_contract)(contract_fields...)

    prefill = prefill_hf_qwen3_moe_offload!(session, Int128[2, 3])
    @test prefill.position == 2
    @test length(prefill.chunks) == 2
    @test size(prefill.logits) == (17, 1, 1)
    @test sum(chunk.expert_bytes_read for chunk in prefill.chunks) ==
        prefill.expert_bytes_read
    @test all(length(chunk.active_experts) == 2 for chunk in prefill.chunks)

    decode = decode_hf_qwen3_moe_offload!(session, big(4))
    @test decode.position == 3
    @test size(decode.logits) == (17, 1, 1)
    @test decode.expert_bytes_read > 0

    # Unused preallocated cache slots may legitimately contain NaNs.  Seed that
    # state explicitly so invalid-input atomicity cannot regress to `==`, which
    # reports identical NaN-bearing snapshots as unequal.
    for layer in session.caches
        tail = (session.position + 1):session.context_tokens
        fill!(@view(layer.keys[:, :, tail, :]), BFloat16(NaN))
        fill!(@view(layer.values[:, :, tail, :]), BFloat16(NaN))
    end
    preserved = _qwen3_offload_session_state(session)
    too_large = big(typemax(Int)) + 1
    for invalid_prompt in (
        Bool[true],
        Float64[2.0],
        Char[Char(2)],
        BigInt[too_large],
    )
        failure = _qwen3_offload_captured_error() do
            prefill_hf_qwen3_moe_offload!(session, invalid_prompt)
        end
        @test failure isa ArgumentError
        @test occursin(
            "Qwen3 MoE offload prompt token",
            sprint(showerror, failure),
        )
        @test isequal(_qwen3_offload_session_state(session), preserved)
    end
    for invalid_token in (true, 4.0, Char(4), too_large)
        failure = _qwen3_offload_captured_error() do
            decode_hf_qwen3_moe_offload!(session, invalid_token)
        end
        @test failure isa ArgumentError
        @test occursin(
            "Qwen3 MoE offload decode token",
            sprint(showerror, failure),
        )
        @test isequal(_qwen3_offload_session_state(session), preserved)
    end


    valid_position = session.position
    session.position = session.context_tokens + 1
    for operation in (
        () -> reset_hf_qwen3_moe_offload_session!(session),
        () -> prefill_hf_qwen3_moe_offload!(session, [2]),
        () -> decode_hf_qwen3_moe_offload!(session, 4),
    )
        rejected = _qwen3_offload_atomic_failure(operation, session)
        @test rejected.failure isa ArgumentError
        @test occursin(
            "position must be in 0:context_tokens",
            sprint(showerror, rejected.failure),
        )
        @test rejected.unchanged
    end
    session.position = valid_position

    valid_chunk = session.prefill_chunk_tokens
    session.prefill_chunk_tokens = 0
    rejected_chunk = _qwen3_offload_atomic_failure(session) do
        reset_hf_qwen3_moe_offload_session!(session)
    end
    @test rejected_chunk.failure isa ArgumentError
    @test occursin(
        "prefill_chunk_tokens must be in 1:context_tokens",
        sprint(showerror, rejected_chunk.failure),
    )
    @test rejected_chunk.unchanged
    session.prefill_chunk_tokens = valid_chunk

    valid_context = session.context_tokens
    session.context_tokens -= 1
    rejected_context = _qwen3_offload_atomic_failure(session) do
        prefill_hf_qwen3_moe_offload!(session, [2])
    end
    @test rejected_context.failure isa DimensionMismatch
    @test occursin(
        "context does not match model.max_seq_len",
        sprint(showerror, rejected_context.failure),
    )
    @test rejected_context.unchanged
    session.context_tokens = valid_context

    removed_cache = pop!(session.caches)
    rejected_layer_count = _qwen3_offload_atomic_failure(session) do
        decode_hf_qwen3_moe_offload!(session, 4)
    end
    @test rejected_layer_count.failure isa DimensionMismatch
    @test occursin(
        "cache layer count does not match model.num_layers",
        sprint(showerror, rejected_layer_count.failure),
    )
    @test rejected_layer_count.unchanged
    push!(session.caches, removed_cache)

    valid_first_cache = session.caches[1]
    invalid_shape = (
        session.model.head_dim,
        session.model.num_kv_heads,
        session.context_tokens - 1,
        1,
    )
    session.caches[1] = LifeAI.BF16AStaticLayerCache(
        zeros(BFloat16, invalid_shape),
        zeros(BFloat16, invalid_shape),
    )
    rejected_geometry = _qwen3_offload_atomic_failure(session) do
        reset_hf_qwen3_moe_offload_session!(session)
    end
    @test rejected_geometry.failure isa DimensionMismatch
    @test occursin(
        "does not match the model/session geometry",
        sprint(showerror, rejected_geometry.failure),
    )
    @test rejected_geometry.unchanged
    session.caches[1] = valid_first_cache

    rejected_alias = _qwen3_offload_atomic_failure(session) do
        session.caches[1] = LifeAI.BF16AStaticLayerCache(
            valid_first_cache.keys,
            valid_first_cache.keys,
        )
    end
    @test rejected_alias.failure isa ArgumentError
    @test occursin(
        "keys and values must use distinct storage",
        sprint(showerror, rejected_alias.failure),
    )
    @test rejected_alias.unchanged

    valid_second_cache = session.caches[2]
    cache_shape = size(valid_first_cache.keys)
    cache_elements = length(valid_first_cache.keys)
    shared_cache_storage = zeros(BFloat16, 3 * cache_elements + 1)
    session.caches[1] = LifeAI.BF16AStaticLayerCache(
        reshape(view(shared_cache_storage, 1:cache_elements), cache_shape),
        reshape(view(
            shared_cache_storage,
            (cache_elements + 2):(2 * cache_elements + 1),
        ), cache_shape),
    )
    session.caches[2] = LifeAI.BF16AStaticLayerCache(
        reshape(view(
            shared_cache_storage,
            2:(cache_elements + 1),
        ), cache_shape),
        reshape(view(
            shared_cache_storage,
            (2 * cache_elements + 2):(3 * cache_elements + 1),
        ), cache_shape),
    )
    rejected_cross_layer_alias = _qwen3_offload_atomic_failure(session) do
        prefill_hf_qwen3_moe_offload!(session, [2])
    end
    @test rejected_cross_layer_alias.failure isa ArgumentError
    @test occursin(
        "must use non-overlapping storage",
        sprint(showerror, rejected_cross_layer_alias.failure),
    )
    @test rejected_cross_layer_alias.unchanged
    session.caches[1] = valid_first_cache
    session.caches[2] = valid_second_cache

    valid_cos = session.cos_table
    valid_sin = session.sin_table
    rope_shape = size(valid_cos)
    rope_elements = length(valid_cos)
    shared_rope_storage = zeros(BFloat16, rope_elements + 1)
    session.cos_table = reshape(
        view(shared_rope_storage, 1:rope_elements),
        rope_shape,
    )
    session.sin_table = reshape(
        view(shared_rope_storage, 2:(rope_elements + 1)),
        rope_shape,
    )
    contract_before_alias = getfield(session, :storage_contract)
    for operation in (
        () -> reset_hf_qwen3_moe_offload_session!(session),
        () -> prefill_hf_qwen3_moe_offload!(session, [2]),
    )
        rejected_rope_alias = _qwen3_offload_atomic_failure(operation, session)
        @test rejected_rope_alias.failure isa ArgumentError
        @test occursin(
            "must use non-overlapping storage",
            sprint(showerror, rejected_rope_alias.failure),
        )
        @test rejected_rope_alias.unchanged
        @test getfield(session, :storage_contract) === contract_before_alias
    end
    session.cos_table = valid_cos
    session.sin_table = valid_sin

    rope_cache_storage = zeros(
        BFloat16,
        2 * cache_elements + 2 * rope_elements,
    )
    session.cos_table = reshape(
        view(rope_cache_storage, 1:rope_elements),
        rope_shape,
    )
    session.sin_table = reshape(view(
        rope_cache_storage,
        (2 * cache_elements + 1):(2 * cache_elements + rope_elements),
    ), rope_shape)
    session.caches[1] = LifeAI.BF16AStaticLayerCache(
        reshape(view(rope_cache_storage, 1:cache_elements), cache_shape),
        reshape(view(
            rope_cache_storage,
            (cache_elements + 1):(2 * cache_elements),
        ), cache_shape),
    )
    rejected_rope_cache_alias = _qwen3_offload_atomic_failure(session) do
        prefill_hf_qwen3_moe_offload!(session, [2])
    end
    @test rejected_rope_cache_alias.failure isa ArgumentError
    @test occursin(
        "must use non-overlapping storage",
        sprint(showerror, rejected_rope_cache_alias.failure),
    )
    @test rejected_rope_cache_alias.unchanged
    session.cos_table = valid_cos
    session.sin_table = valid_sin
    session.caches[1] = valid_first_cache

    valid_first_block = session.resident_blocks[1]
    valid_second_block = session.resident_blocks[2]
    q_shape = size(valid_first_block.attn.q_proj.weight)
    q_elements = length(valid_first_block.attn.q_proj.weight)
    shared_resident_storage = zeros(BFloat16, q_elements + 1)
    session.resident_blocks[1] = _qwen3_offload_with_q_weight(
        valid_first_block,
        reshape(view(shared_resident_storage, 1:q_elements), q_shape),
    )
    session.resident_blocks[2] = _qwen3_offload_with_q_weight(
        valid_second_block,
        reshape(view(shared_resident_storage, 2:(q_elements + 1)), q_shape),
    )
    rejected_resident_alias = _qwen3_offload_atomic_failure(session) do
        reset_hf_qwen3_moe_offload_session!(session)
    end
    @test rejected_resident_alias.failure isa ArgumentError
    @test occursin(
        "must use non-overlapping storage",
        sprint(showerror, rejected_resident_alias.failure),
    )
    @test rejected_resident_alias.unchanged
    session.resident_blocks[1] = valid_first_block
    session.resident_blocks[2] = valid_second_block

    rope_resident_storage = zeros(BFloat16, q_elements + rope_elements)
    session.cos_table = reshape(
        view(rope_resident_storage, 1:rope_elements),
        rope_shape,
    )
    session.sin_table = reshape(view(
        rope_resident_storage,
        (q_elements + 1):(q_elements + rope_elements),
    ), rope_shape)
    session.resident_blocks[1] = _qwen3_offload_with_q_weight(
        valid_first_block,
        reshape(view(rope_resident_storage, 1:q_elements), q_shape),
    )
    rejected_rope_resident_alias = _qwen3_offload_atomic_failure(session) do
        prefill_hf_qwen3_moe_offload!(session, [2])
    end
    @test rejected_rope_resident_alias.failure isa ArgumentError
    @test occursin(
        "must use non-overlapping storage",
        sprint(showerror, rejected_rope_resident_alias.failure),
    )
    @test rejected_rope_resident_alias.unchanged
    session.cos_table = valid_cos
    session.sin_table = valid_sin
    session.resident_blocks[1] = valid_first_block

    valid_final_scale = session.final_scale
    valid_logits_weight = session.logits_weight
    logits_shape = size(valid_logits_weight)
    logits_elements = length(valid_logits_weight)
    final_logits_storage = zeros(BFloat16, logits_elements)
    session.final_scale = reshape(view(
        final_logits_storage,
        1:length(valid_final_scale),
    ), size(valid_final_scale))
    session.logits_weight = reshape(
        view(final_logits_storage, 1:logits_elements),
        logits_shape,
    )
    rejected_final_logits_alias = _qwen3_offload_atomic_failure(session) do
        reset_hf_qwen3_moe_offload_session!(session)
    end
    @test rejected_final_logits_alias.failure isa ArgumentError
    @test occursin(
        "must use non-overlapping storage",
        sprint(showerror, rejected_final_logits_alias.failure),
    )
    @test rejected_final_logits_alias.unchanged
    session.final_scale = valid_final_scale
    session.logits_weight = valid_logits_weight

    disjoint_storage = zeros(
        BFloat16,
        2 * rope_elements + 2 * cache_elements,
    )
    disjoint_cos = reshape(
        view(disjoint_storage, 1:rope_elements),
        rope_shape,
    )
    disjoint_sin = reshape(view(
        disjoint_storage,
        (rope_elements + 1):(2 * rope_elements),
    ), rope_shape)
    disjoint_keys = reshape(view(
        disjoint_storage,
        (2 * rope_elements + 1):(2 * rope_elements + cache_elements),
    ), cache_shape)
    disjoint_values = reshape(view(
        disjoint_storage,
        (2 * rope_elements + cache_elements + 1):length(disjoint_storage),
    ), cache_shape)
    copyto!(disjoint_cos, valid_cos)
    copyto!(disjoint_sin, valid_sin)
    copyto!(disjoint_keys, valid_first_cache.keys)
    copyto!(disjoint_values, valid_first_cache.values)
    session.cos_table = disjoint_cos
    session.sin_table = disjoint_sin
    session.caches[1] = LifeAI.BF16AStaticLayerCache(
        disjoint_keys,
        disjoint_values,
    )
    contract_before_disjoint = getfield(session, :storage_contract)
    disjoint_prefill = prefill_hf_qwen3_moe_offload!(session, [2])
    @test disjoint_prefill.position == 1
    recaptured_contract = getfield(session, :storage_contract)
    @test recaptured_contract !== contract_before_disjoint
    @test getfield(recaptured_contract, :cos_table) === disjoint_cos
    @test getfield(recaptured_contract, :cache_layers)[1] === session.caches[1]
    @test reset_hf_qwen3_moe_offload_session!(session).position == 0
    @test getfield(session, :storage_contract) === recaptured_contract
    session.cos_table = valid_cos
    session.sin_table = valid_sin
    session.caches[1] = valid_first_cache
    contract_before_restore = getfield(session, :storage_contract)
    @test reset_hf_qwen3_moe_offload_session!(session).position == 0
    restored_contract = getfield(session, :storage_contract)
    @test restored_contract !== contract_before_restore
    @test reset_hf_qwen3_moe_offload_session!(session).position == 0
    @test getfield(session, :storage_contract) === restored_contract

    rejected_dtype = _qwen3_offload_atomic_failure(session) do
        session.caches[1] = LifeAI.BF16AStaticLayerCache(
            zeros(Float32, size(valid_first_cache.keys)),
            zeros(Float32, size(valid_first_cache.values)),
        )
    end
    @test rejected_dtype.failure isa ArgumentError
    @test occursin(
        "cache storage must use BFloat16",
        sprint(showerror, rejected_dtype.failure),
    )
    @test rejected_dtype.unchanged

    @test reset_hf_qwen3_moe_offload_session!(session).position == 0
end

@testset "Qwen3 MoE offloaded continuation scores and expert traffic" begin
    score = LifeAI.score_hf_qwen3_moe_offload!
    session = load_hf_qwen3_moe_offload_session(
        QWEN3_MOE_TINY_OFFLOAD_FIXTURE;
        context_tokens=5,
        prefill_chunk_tokens=1,
        grouped_experts=false,
        expert_cache_budget_bytes=8 * 144,
        expert_gc_interval_layers=0,
    )
    prompt = Int32[2, 3]
    paths = [[4, 6, 7, 8], [5, 6, 7], [4, 6], [4, 7, 8], [4, 6, 7, 8], [5, 6, 8]]

    # Force each path from a fresh prompt and normalize the full vocabulary.
    expected = map(paths) do path
        step = prefill_hf_qwen3_moe_offload!(session, prompt)
        scores = Float64[]
        for (i, id) in enumerate(path)
            values = Float64.(LifeAI._sampling_float32(vec(step.logits)))
            values .-= maximum(values)
            push!(scores, values[id] - log(sum(exp, values)))
            i == length(path) || (step = decode_hf_qwen3_moe_offload!(session, id))
        end
        scores
    end
    prefill_hf_qwen3_moe_offload!(session, prompt)
    next_step = decode_hf_qwen3_moe_offload!(session, 9)
    clear_hf_qwen3_moe_expert_cache!(session)
    for layer in session.caches
        fill!(layer.keys, BFloat16(NaN))
        fill!(layer.values, BFloat16(NaN))
    end
    scored = score(session, prompt, paths)
    @test scored.prompt_ids == prompt && scored.ranking === :sum
    @test scored.best_index == argmax(sum.(expected))
    @test scored.decode_steps == 6
    @test length(scored.results) == length(paths)
    for (result, path, scores) in zip(scored.results, paths, expected)
        @test result.token_ids == path
        @test result.token_logprobs ≈ scores
        @test result.logprob ≈ sum(scores)
        @test result.mean_logprob ≈ sum(scores) / length(scores)
    end
    # The two prompt tokens route through all eight layer/expert pairs.
    # Every distinct prefix then hits two experts per layer.
    cold = qwen3_moe_expert_cache_stats(session)
    @test cold.entries == cold.misses == 8
    @test cold.bytes_read == cold.bytes_uploaded == 8 * 144
    @test cold.hits == 4 * scored.decode_steps
    @test session.position == length(prompt)
    resumed = decode_hf_qwen3_moe_offload!(session, 9)
    @test resumed.logits == next_step.logits
    @test resumed.active_experts == next_step.active_experts
    @test resumed.expert_cache.hits == cold.hits + 4
    averaged = score(session, prompt, paths; ranking=:mean)
    @test averaged.results == scored.results
    @test averaged.ranking === :mean
    @test averaged.best_index == argmax([r.mean_logprob for r in scored.results])
    warm = qwen3_moe_expert_cache_stats(session)
    @test warm.hits == cold.hits + cold.misses
    @test warm.misses == warm.bytes_read == warm.bytes_uploaded == 0

    full = fill(2, session.context_tokens)
    @test score(session, full, [[1], [3]]).decode_steps == 0
    @test session.position == session.context_tokens
    last_used = copy(session.expert_cache_last_used)
    for (tokens, choices, ranking) in (
        (full, [[1, 3]], :sum), (prompt, [[1], fill(1, 5)], :mean),
        (Int[], [[1]], :sum), (Bool[true], [[1]], :sum),
        (prompt, [[1], [18]], :sum), (prompt, [Int[]], :mean),
        (prompt, ["text"], :sum), (prompt, [[1]], :invalid),
    )
        rejected = _qwen3_offload_atomic_failure(session) do
            score(session, tokens, choices; ranking)
        end
        @test rejected.failure isa ArgumentError
        @test rejected.unchanged
        @test session.expert_cache_last_used == last_used
    end

    # Evictions during sibling traversal must preserve both scores and routes.
    configure_hf_qwen3_moe_expert_cache!(session; budget_bytes=4 * 144,
        dispatch=:scattered, miss_pipeline=:overlapped, read_workers=2)
    @test score(session, prompt, paths) == scored
    limited = qwen3_moe_expert_cache_stats(session)
    @test limited.evictions > 0 && limited.peak_bytes <= limited.budget_bytes
    @test limited.hits + limited.misses == cold.hits + cold.misses
    @test limited.host_buffer_borrows == limited.host_buffer_returns
    @test decode_hf_qwen3_moe_offload!(session, 9).logits == next_step.logits

    # Simulate a transfer failure after prefill and one successful decode.
    to_device = session.to_device
    session.to_device = x -> session.position == 3 ? error("transfer failed") : to_device(x)
    failure = try
        _qwen3_offload_captured_error(() -> score(session, prompt, [[4, 6, 7]]))
    finally
        session.to_device = to_device
    end
    @test failure isa ErrorException && failure.msg == "transfer failed"
    @test session.position == 0
    @test_throws ArgumentError decode_hf_qwen3_moe_offload!(session, 9)
    @test score(session, prompt, paths) == scored
end

@testset "Qwen3 MoE reusable scoring owns KV, expert state and traffic" begin
    prepare = prepare_hf_qwen3_moe_offload_scoring
    source = load_hf_qwen3_moe_offload_session(
        QWEN3_MOE_TINY_OFFLOAD_FIXTURE;
        context_tokens=8, prefill_chunk_tokens=3, grouped_experts=false,
        expert_cache_budget_bytes=4 * 144, expert_cache_dispatch=:scattered,
        expert_miss_pipeline=:overlapped, expert_read_workers=2,
        expert_gc_interval_layers=0,
    )
    prompt = Int32[2, 3]
    paths = [[4, 6, 7, 8], [5, 6, 7], [4, 6], [4, 7, 8], [4, 6, 7, 8], [5]]
    expected = score_hf_qwen3_moe_offload!(source, prompt, paths)
    plan = prepare_hf_candidates(paths; vocab_size=32)
    @test score_hf_qwen3_moe_offload!(source, prompt, plan) == expected
    outside = prepare_hf_candidates([[4, 6], [4, 18]]; vocab_size=32)
    rejected = _qwen3_offload_atomic_failure(source) do
        score_hf_qwen3_moe_offload!(source, prompt, outside)
    end
    @test rejected.failure isa ArgumentError && rejected.unchanged
    prefill_hf_qwen3_moe_offload!(source, [7, 8])
    resumed = decode_hf_qwen3_moe_offload!(source, 9)
    prefill_hf_qwen3_moe_offload!(source, [7, 8])
    preserved = _qwen3_offload_session_state(source)
    entries = copy(source.expert_cache)
    last_used = copy(source.expert_cache_last_used)
    clock = source.expert_cache_clock
    generation = source.expert_cache_entry_generation
    @test !isempty(entries)

    for bad in (true, 0, -1, 1.0, 8, big(typemax(Int)) + 1)
        @test_throws ArgumentError prepare(source, prompt; max_candidate_tokens=bad)
    end
    for bad in (Int[], Bool[true], [0], [18], "text")
        @test_throws ArgumentError prepare(source, bad; max_candidate_tokens=1)
    end
    # Force the slow validation path. Neither a failed nor a successful
    # preparation should refresh the source's storage contract.
    contract = source.storage_contract
    source.resident_blocks = copy(source.resident_blocks)
    fail = Ref(false)
    source.to_device = x -> fail[] && x isa AbstractMatrix{<:Integer} ?
        error("route upload failed") : x
    fail[] = true
    @test_throws ErrorException prepare(source, prompt; max_candidate_tokens=4)
    fail[] = false
    input = copy(prompt)
    prepared = prepare(source, input; max_candidate_tokens=Int128(4))
    fill!(input, 1)
    @test prepared isa HFScoringPrompt
    @test prepared.prompt_ids == prompt
    @test prepared.tokenizer === nothing
    private = prepared.advance.session
    @test private !== source
    @test private.context_tokens == 5
    @test private.model === source.model
    @test private.logits_weight === source.logits_weight
    @test private.final_scale === source.final_scale
    @test private.cos_table === source.cos_table
    @test private.resident_blocks !== source.resident_blocks
    @test all(private.resident_blocks .=== source.resident_blocks)
    @test private.expert_cache !== source.expert_cache
    @test private.expert_cache_last_used !== source.expert_cache_last_used
    @test private.expert_read_buffer_pool !== source.expert_read_buffer_pool
    @test private.expert_cache_budget_bytes == source.expert_cache_budget_bytes
    @test private.expert_cache_misses > 0
    for (owned, original) in zip(private.caches, source.caches)
        @test size(owned.keys, 3) == size(owned.values, 3) == 5
        @test !Base.mightalias(owned.keys, original.keys)
        @test !Base.mightalias(owned.values, original.values)
    end
    # A valid model-wide length can still exceed the private window. Reject
    # it before an attempted second prefill destroys the saved root.
    rejected = _qwen3_offload_atomic_failure(private) do
        score_hf_qwen3_moe_offload!(private, prompt, [fill(1, 5)])
    end
    @test rejected.failure isa ArgumentError && rejected.unchanged
    @test_throws ArgumentError prepare(private, prompt; max_candidate_tokens=5)
    @test_throws ArgumentError score_hf_continuations(prepared, ["text"])
    @test_throws ArgumentError top_hf_continuations(prepared, [[1], fill(1, 5)])
    @test score_hf_continuations(prepared, paths) == expected
    @test score_hf_continuations(prepared, plan) == expected
    @test_throws ArgumentError score_hf_continuations(prepared, outside)
    for ranking in (:sum, :mean)
        field = ranking === :sum ? :logprob : :mean_logprob
        order = sortperm(expected.results; by=row -> getproperty(row, field), rev=true)
        for k in (1, length(paths))
            best = top_hf_continuations(prepared, paths; k, ranking)
            @test best.indices == order[1:k]
            @test best.results == expected.results[order[1:k]]
            @test best.decode_steps <= expected.decode_steps
            @test top_hf_continuations(prepared, plan; k, ranking) == best
        end
        decision = decide_hf_continuation(prepared, paths; ranking)
        distinct = unique(i -> paths[i], order)[1:2]
        @test decision.indices == distinct
        @test decision.results == expected.results[distinct]
        @test decision.decode_steps <= expected.decode_steps
        @test decide_hf_continuation(prepared, plan; ranking) == decision
        unique_top = top_hf_continuations(prepared, plan; k=4, ranking, distinct=true)
        @test unique_top.indices == unique(i -> paths[i], order)[1:4]
        @test unique_top.results == expected.results[unique_top.indices]
        @test top_hf_continuations((prepared, prepared), plan; k=4, ranking, distinct=true) ==
            [unique_top, unique_top]
    end
    # Interrupt a branch after its first KV write, then reuse the saved root.
    fail[] = true
    @test_throws ErrorException score_hf_continuations(prepared, [[4, 6, 7]])
    @test top_hf_continuations(prepared, [[1], [2]]).decode_steps == 0
    fail[] = false
    @test score_hf_continuations(prepared, paths) == expected
    @test isequal(_qwen3_offload_session_state(source), preserved)
    @test source.storage_contract === contract
    @test source.expert_cache_clock == clock
    @test source.expert_cache_entry_generation == generation
    @test source.expert_cache_last_used == last_used
    @test source.expert_cache == entries
    @test decode_hf_qwen3_moe_offload!(source, 9).logits == resumed.logits

    configure_hf_qwen3_moe_expert_cache!(source; budget_bytes=0,
        dispatch=:materialized, miss_pipeline=:sequential)
    reset_hf_qwen3_moe_offload_session!(source)
    @test score_hf_continuations(prepared, reverse(paths)).results == reverse(expected.results)
    @test private.expert_cache_budget_bytes == 4 * 144
    @test private.expert_cache_evictions > 0
    @test isempty(source.expert_cache) && source.position == 0
    short = prepare(source, [2]; max_candidate_tokens=1)
    @test short.advance.session.prefill_chunk_tokens == 1
    @test score_hf_continuations(short, [[1], [2]]).decode_steps == 0
    full = prepare(source, fill(2, 8); max_candidate_tokens=1)
    @test top_hf_continuations(full, [[4], [4]]; k=2).indices == [1, 2]
    @test_throws ArgumentError decide_hf_continuation(full, [[4], [4]])
    @test decide_hf_continuation(full, [[4], [6], [4]]).decode_steps == 0
    @test source.expert_bytes_read == 0 && source.position == 0
end

@testset "Qwen3 MoE real GPU offload result contract" begin
    repo_root = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
    summary_path = joinpath(
        repo_root,
        "benchmark_results",
        "qwen3_moe_cuda_offload",
        "summary.json",
    )
    summary = JSON3.read(read(summary_path, String))
    @test Int(summary["schema_version"]) == 1
    @test String(summary["model_id"]) == "Qwen/Qwen3-30B-A3B"
    @test Int(summary["session"]["context_tokens"]) == 40_960
    @test Bool(summary["session"]["full_context_cache_allocated"])
    @test Int(summary["session"]["kv_cache_bytes"]) == 4_026_531_840
    @test Int(summary["session"]["working_set_floor_bytes"]) == 7_694_348_288

    two_token = summary["two_token_reference"]
    @test Bool(two_token["grouped"]["prefill_argmax_match"])
    @test Bool(two_token["grouped"]["decode_argmax_match"])
    @test Float64(two_token["grouped_over_scalar_speedup"]["prefill"]) < 1
    @test Float64(two_token["grouped_over_scalar_speedup"]["decode"]) < 1

    wide = summary["thirty_two_token_reference"]
    @test Bool(wide["path_argmax_match"])
    @test Float64(wide["grouped_over_scalar_speedup"]["prefill"]) > 1
    @test Float64(wide["grouped_over_scalar_speedup"]["decode"]) > 1
    @test Int(wide["grouped"]["prompt_active_experts_maximum"]) < 128
    @test !Bool(summary["decision"]["full_window_prefill_executed"])

    for (name, relative_path) in (
        "benchmark_script" => joinpath(
            "scripts",
            "benchmark_qwen3_moe_cuda_offload.jl",
        ),
        "offload_implementation" => joinpath(
            "src",
            "generation",
            "qwen3_moe_offload.jl",
        ),
    )
        status = qwen3_moe_historical_benchmark_source_status(
            summary_path,
            summary,
            name,
            relative_path,
        )
        @test status.source_path_matches
        @test status.digest_is_sha256
        @test status.current_source_exists
        @test status.report_registered
        @test status.snapshot_registered
        @test status.digest_matches_snapshot
        if status.git_snapshot_matches !== nothing
            @test status.git_snapshot_matches
        end
    end
end
