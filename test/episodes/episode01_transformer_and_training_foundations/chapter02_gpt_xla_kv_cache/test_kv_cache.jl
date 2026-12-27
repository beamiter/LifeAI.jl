using Test
using Random
using Lux
using BFloat16s: BFloat16
import MLDataDevices
using LifeAI:
    ByteBPETokenizer,
    ByteTokenizer,
    GPTModel,
    GPTKVCache,
    LayerKVCache,
    StaticGPTKVCache,
    StaticLayerKVCache,
    _append_kv,
    _generation_forward,
    _sampling_distribution,
    _sample_categorical,
    decode_step,
    encode,
    fit_tokenizer,
    generate,
    generate_cached,
    init_kv_cache,
    init_static_kv_cache,
    prefill

struct _Ch02OffsetArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    parent::A
    offsets::NTuple{N,Int}
end

Base.size(array::_Ch02OffsetArray) = size(array.parent)
Base.axes(array::_Ch02OffsetArray{T,N}) where {T,N} = ntuple(N) do dimension
    parent_axis = axes(array.parent, dimension)
    offset = array.offsets[dimension]
    return (first(parent_axis) + offset):(last(parent_axis) + offset)
end
Base.IndexStyle(::Type{<:_Ch02OffsetArray}) = IndexCartesian()
function Base.getindex(
    array::_Ch02OffsetArray{T,N},
    indices::Vararg{Int,N},
) where {T,N}
    parent_indices = ntuple(
        dimension -> indices[dimension] - array.offsets[dimension],
        N,
    )
    return getindex(array.parent, parent_indices...)
end

struct _Ch02ForeignDevice <: MLDataDevices.AbstractDevice end

struct _Ch02ForeignDeviceArray{T,N,A<:AbstractArray{T,N}} <:
    AbstractArray{T,N}
    parent::A
end

Base.size(array::_Ch02ForeignDeviceArray) = size(array.parent)
Base.axes(array::_Ch02ForeignDeviceArray) = axes(array.parent)
Base.IndexStyle(::Type{<:_Ch02ForeignDeviceArray}) = IndexCartesian()
Base.getindex(array::_Ch02ForeignDeviceArray, indices...) =
    getindex(array.parent, indices...)
MLDataDevices.get_device(::_Ch02ForeignDeviceArray) = _Ch02ForeignDevice()

function _ch02_captured_error(f)
    try
        f()
    catch error
        return sprint(showerror, error)
    end
    return nothing
end

@testset "LayerKVCache seals dynamic storage invariants" begin
    empty_cache = LayerKVCache()
    @test empty_cache.keys === nothing
    @test empty_cache.values === nothing
    @test isempty(empty_cache)
    @test isempty(LayerKVCache(nothing, nothing))

    keys = reshape(collect(Int32, 1:24), 2, 3, 4, 1)
    values = reshape(collect(Int32, 25:48), 2, 3, 4, 1)
    cache = LayerKVCache(keys, values)
    @test cache.keys === keys
    @test cache.values === values
    @test length(cache) == 4
    @test eltype(cache.keys) == Int32

    @test_throws MethodError LayerKVCache(nothing, values)
    @test_throws MethodError LayerKVCache(keys, nothing)
    @test_throws MethodError LayerKVCache(1, 2)
    @test_throws MethodError LayerKVCache{Nothing,Nothing}(nothing, nothing)
    @test_throws MethodError LayerKVCache{
        typeof(keys),
        typeof(values),
    }(keys, values)
    @test_throws DimensionMismatch LayerKVCache(
        zeros(Float32, 2, 3, 4),
        zeros(Float32, 2, 3, 4),
    )
    @test_throws DimensionMismatch LayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        zeros(Float32, 2, 3, 5, 1),
    )
    @test_throws ArgumentError LayerKVCache(
        zeros(Float32, 2, 3, 0, 1),
        zeros(Float32, 2, 3, 0, 1),
    )
    @test_throws ArgumentError LayerKVCache(
        _Ch02OffsetArray(zeros(Float32, 2, 3, 4, 1), (1, 0, 0, 0)),
        zeros(Float32, 2, 3, 4, 1),
    )
    @test_throws ArgumentError LayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        _Ch02OffsetArray(zeros(Float32, 2, 3, 4, 1), (0, 0, 1, 0)),
    )
    @test_throws ArgumentError LayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        zeros(Float64, 2, 3, 4, 1),
    )
    @test_throws ArgumentError LayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        _Ch02ForeignDeviceArray(zeros(Float32, 2, 3, 4, 1)),
    )
    @test_throws ArgumentError LayerKVCache(keys, keys)

    first_keys = zeros(Float32, 2, 3, 2, 1)
    first_values = ones(Float32, 2, 3, 2, 1)
    first_cache = _append_kv(LayerKVCache(), first_keys, first_values)
    @test first_cache.keys === first_keys
    @test first_cache.values === first_values
    @test_throws DimensionMismatch _append_kv(
        LayerKVCache(),
        zeros(Float32, 2, 3, 1),
        ones(Float32, 2, 3, 1),
    )
    @test_throws ArgumentError _append_kv(
        LayerKVCache(),
        _Ch02OffsetArray(zeros(Float32, 2, 3, 1, 1), (0, 1, 0, 0)),
        ones(Float32, 2, 3, 1, 1),
    )
    @test_throws DimensionMismatch _append_kv(
        LayerKVCache(),
        zeros(Float32, 2, 3, 1, 1),
        ones(Float32, 2, 4, 1, 1),
    )
    shared = zeros(Float32, 2, 3, 1, 1)
    @test_throws ArgumentError _append_kv(LayerKVCache(), shared, shared)
    @test_throws ArgumentError _append_kv(
        first_cache,
        zeros(Float64, 2, 3, 1, 1),
        ones(Float64, 2, 3, 1, 1),
    )
end

@testset "StaticLayerKVCache seals fixed storage invariants" begin
    keys = zeros(Float32, 2, 3, 4, 1)
    values = ones(Float32, 2, 3, 4, 1)
    cache = StaticLayerKVCache(keys, values)
    @test cache.keys === keys
    @test cache.values === values
    @test size(cache.keys) == (2, 3, 4, 1)
    @test eltype(cache.values) === Float32

    float16_keys = zeros(Float16, 2, 3, 4, 1)
    float16_values = ones(Float16, 2, 3, 4, 1)
    float16_cache = StaticLayerKVCache(float16_keys, float16_values)
    @test float16_cache.keys === float16_keys
    @test float16_cache.values === float16_values

    float64_keys = zeros(Float64, 2, 3, 4, 1)
    float64_values = ones(Float64, 2, 3, 4, 1)
    float64_cache = StaticLayerKVCache(float64_keys, float64_values)
    @test float64_cache.keys === float64_keys
    @test float64_cache.values === float64_values

    bfloat16_keys = zeros(BFloat16, 2, 3, 4, 1)
    bfloat16_values = ones(BFloat16, 2, 3, 4, 1)
    bfloat16_cache = StaticLayerKVCache(bfloat16_keys, bfloat16_values)
    @test bfloat16_cache.keys === bfloat16_keys
    @test bfloat16_cache.values === bfloat16_values

    @test_throws MethodError StaticLayerKVCache(1, 2)
    @test_throws MethodError StaticLayerKVCache{
        typeof(keys),
        typeof(values),
    }(keys, values)
    @test_throws DimensionMismatch StaticLayerKVCache(
        zeros(Float32, 2, 3, 4),
        zeros(Float32, 2, 3, 4),
    )
    @test_throws DimensionMismatch StaticLayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        zeros(Float32, 2, 3, 4, 1, 1),
    )
    @test_throws DimensionMismatch StaticLayerKVCache(
        keys,
        zeros(Float32, 2, 3, 5, 1),
    )

    base_shape = size(keys)
    for dimension in 1:4
        empty_shape = ntuple(
            index -> index == dimension ? 0 : base_shape[index],
            4,
        )
        @test_throws ArgumentError StaticLayerKVCache(
            zeros(Float32, empty_shape),
            zeros(Float32, empty_shape),
        )
    end
    @test_throws ArgumentError StaticLayerKVCache(
        _Ch02OffsetArray(keys, (1, 0, 0, 0)),
        values,
    )
    @test_throws ArgumentError StaticLayerKVCache(
        keys,
        _Ch02OffsetArray(values, (0, 0, 1, 0)),
    )
    @test_throws ArgumentError StaticLayerKVCache(
        zeros(Int32, 2, 3, 4, 1),
        ones(Int32, 2, 3, 4, 1),
    )
    @test_throws ArgumentError StaticLayerKVCache(
        zeros(ComplexF32, 2, 3, 4, 1),
        ones(ComplexF32, 2, 3, 4, 1),
    )
    @test_throws ArgumentError StaticLayerKVCache(
        keys,
        zeros(Float64, 2, 3, 4, 1),
    )
    @test_throws ArgumentError StaticLayerKVCache(
        keys,
        _Ch02ForeignDeviceArray(values),
    )
    @test_throws ArgumentError StaticLayerKVCache(keys, keys)
end

@testset "StaticGPTKVCache seals fixed container invariants" begin
    shape = (2, 3, 4, 2)
    first_layer = StaticLayerKVCache(
        zeros(Float32, shape),
        ones(Float32, shape),
    )
    second_layer = StaticLayerKVCache(
        fill(2.0f0, shape),
        fill(3.0f0, shape),
    )
    layers = (first_layer, second_layer)
    cache = StaticGPTKVCache(layers, Int16(2), UInt8(2), Int128(4))
    @test cache.layers === layers
    @test cache.position === Int32(2)
    @test cache.batch_size === 2
    @test cache.max_seq_len === 4
    @test length(cache) == 2
    @test !isempty(cache)

    empty_cache = StaticGPTKVCache((first_layer,), UInt128(0), 2, 4)
    @test empty_cache.position === Int32(0)
    @test isempty(empty_cache)

    @test_throws MethodError StaticGPTKVCache{
        typeof(layers),
        Int32,
    }(layers, Int32(2), 2, 4)

    overflow = big(typemax(Int)) + 1
    invalid_metadata_cases = (
        () -> StaticGPTKVCache(layers, true, 2, 4),
        () -> StaticGPTKVCache(layers, 1.5, 2, 4),
        () -> StaticGPTKVCache(layers, overflow, 2, 4),
        () -> StaticGPTKVCache(layers, -1, 2, 4),
        () -> StaticGPTKVCache(layers, 5, 2, 4),
        () -> StaticGPTKVCache(layers, 0, false, 4),
        () -> StaticGPTKVCache(layers, 0, 1.5, 4),
        () -> StaticGPTKVCache(layers, 0, overflow, 4),
        () -> StaticGPTKVCache(layers, 0, 0, 4),
        () -> StaticGPTKVCache(layers, 0, 2, false),
        () -> StaticGPTKVCache(layers, 0, 2, 1.5),
        () -> StaticGPTKVCache(layers, 0, 2, overflow),
        () -> StaticGPTKVCache(layers, 0, 2, 0),
        () -> StaticGPTKVCache(layers, 0, 2, big(typemax(Int32)) + 1),
    )
    for build in invalid_metadata_cases
        @test_throws ArgumentError build()
    end

    @test_throws ArgumentError StaticGPTKVCache(collect(layers), 0, 2, 4)
    @test_throws ArgumentError StaticGPTKVCache((), 0, 2, 4)
    @test_throws ArgumentError StaticGPTKVCache((1,), 0, 2, 4)

    wrong_capacity = StaticLayerKVCache(
        zeros(Float32, 2, 3, 3, 2),
        ones(Float32, 2, 3, 3, 2),
    )
    @test_throws DimensionMismatch StaticGPTKVCache(
        (wrong_capacity,),
        0,
        2,
        4,
    )
    wrong_batch = StaticLayerKVCache(
        zeros(Float32, 2, 3, 4, 1),
        ones(Float32, 2, 3, 4, 1),
    )
    @test_throws DimensionMismatch StaticGPTKVCache((wrong_batch,), 0, 2, 4)
    wrong_shape = StaticLayerKVCache(
        zeros(Float32, 3, 3, 4, 2),
        ones(Float32, 3, 3, 4, 2),
    )
    @test_throws DimensionMismatch StaticGPTKVCache(
        (first_layer, wrong_shape),
        0,
        2,
        4,
    )
    float64_layer = StaticLayerKVCache(
        zeros(Float64, shape),
        ones(Float64, shape),
    )
    @test_throws ArgumentError StaticGPTKVCache(
        (first_layer, float64_layer),
        0,
        2,
        4,
    )
    foreign_layer = StaticLayerKVCache(
        _Ch02ForeignDeviceArray(zeros(Float32, shape)),
        _Ch02ForeignDeviceArray(ones(Float32, shape)),
    )
    @test_throws ArgumentError StaticGPTKVCache(
        (first_layer, foreign_layer),
        0,
        2,
        4,
    )
    @test_throws ArgumentError StaticGPTKVCache(
        (first_layer, first_layer),
        0,
        2,
        4,
    )
    reused_key_layer = StaticLayerKVCache(
        first_layer.keys,
        fill(4.0f0, shape),
    )
    @test_throws ArgumentError StaticGPTKVCache(
        (first_layer, reused_key_layer),
        0,
        2,
        4,
    )
end

@testset "GPTKVCache seals dynamic container invariants" begin
    empty_layers = (LayerKVCache(), LayerKVCache())
    empty_cache = GPTKVCache(empty_layers, Int32(0), BigInt(2))
    @test empty_cache.layers === empty_layers
    @test empty_cache.position === 0
    @test empty_cache.batch_size === 2
    @test isempty(empty_cache)
    @test length(empty_cache) == 0
    @test_throws MethodError GPTKVCache{typeof(empty_layers)}(
        empty_layers,
        0,
        2,
    )

    shape = (2, 3, 4, 2)
    first_layer = LayerKVCache(
        zeros(Int32, shape),
        ones(Int32, shape),
    )
    second_layer = LayerKVCache(
        fill(Int32(2), shape),
        fill(Int32(3), shape),
    )
    populated_layers = (first_layer, second_layer)
    populated = GPTKVCache(populated_layers, 4, 2)
    @test populated.layers === populated_layers
    @test length(populated) == 4
    @test !isempty(populated)
    @test eltype(populated.layers[1].keys) == Int32

    overflow = big(typemax(Int)) + 1
    invalid_metadata_cases = (
        (
            () -> GPTKVCache(empty_layers, true, 2),
            "ArgumentError: GPT KV cache position must be an integer",
        ),
        (
            () -> GPTKVCache(empty_layers, 1.5, 2),
            "ArgumentError: GPT KV cache position must be an integer",
        ),
        (
            () -> GPTKVCache(empty_layers, overflow, 2),
            "ArgumentError: GPT KV cache position is outside the host integer range",
        ),
        (
            () -> GPTKVCache(empty_layers, -1, 2),
            "ArgumentError: GPT KV cache position must be non-negative",
        ),
        (
            () -> GPTKVCache(empty_layers, 0, false),
            "ArgumentError: GPT KV cache batch_size must be an integer",
        ),
        (
            () -> GPTKVCache(empty_layers, 0, 1.5),
            "ArgumentError: GPT KV cache batch_size must be an integer",
        ),
        (
            () -> GPTKVCache(empty_layers, 0, overflow),
            "ArgumentError: GPT KV cache batch_size is outside the host integer range",
        ),
        (
            () -> GPTKVCache(empty_layers, 0, 0),
            "ArgumentError: GPT KV cache batch_size must be positive",
        ),
    )
    for (build, message) in invalid_metadata_cases
        @test _ch02_captured_error(build) == message
    end

    invalid_layer_cases = (
        (
            () -> GPTKVCache(collect(empty_layers), 0, 2),
            "ArgumentError: GPT KV cache layers must be a tuple",
        ),
        (
            () -> GPTKVCache((), 0, 2),
            "ArgumentError: GPT KV cache layers must not be empty",
        ),
        (
            () -> GPTKVCache((1,), 0, 2),
            "ArgumentError: GPT KV cache layer 1 must be LayerKVCache storage",
        ),
        (
            () -> GPTKVCache((first_layer,), 0, 2),
            "DimensionMismatch: empty GPT KV cache contains layer storage",
        ),
        (
            () -> GPTKVCache((LayerKVCache(),), 1, 2),
            "DimensionMismatch: populated GPT KV cache is missing layer 1 storage",
        ),
        (
            () -> GPTKVCache((first_layer, LayerKVCache()), 4, 2),
            "DimensionMismatch: populated GPT KV cache is missing layer 2 storage",
        ),
        (
            () -> GPTKVCache((first_layer,), 3, 2),
            "DimensionMismatch: GPT KV cache token dimension must match position",
        ),
        (
            () -> GPTKVCache((first_layer,), 4, 1),
            "DimensionMismatch: GPT KV cache batch dimension must match batch_size",
        ),
    )
    for (build, message) in invalid_layer_cases
        @test _ch02_captured_error(build) == message
    end

    wrong_shape_layer = LayerKVCache(
        zeros(Int32, 4, 3, 4, 2),
        ones(Int32, 4, 3, 4, 2),
    )
    @test _ch02_captured_error() do
        GPTKVCache((first_layer, wrong_shape_layer), 4, 2)
    end == "DimensionMismatch: GPT KV cache layer shapes must match"

    wrong_dtype_layer = LayerKVCache(
        zeros(Float32, shape),
        ones(Float32, shape),
    )
    @test _ch02_captured_error() do
        GPTKVCache((first_layer, wrong_dtype_layer), 4, 2)
    end == "ArgumentError: GPT KV cache layer dtypes must match"

    foreign_layer = LayerKVCache(
        _Ch02ForeignDeviceArray(zeros(Int32, shape)),
        _Ch02ForeignDeviceArray(ones(Int32, shape)),
    )
    @test _ch02_captured_error() do
        GPTKVCache((first_layer, foreign_layer), 4, 2)
    end == "ArgumentError: GPT KV cache layer devices must match"

    @test _ch02_captured_error() do
        GPTKVCache((first_layer, first_layer), 4, 2)
    end == "ArgumentError: GPT KV cache layers must use distinct storage"

    cross_reused_layer = LayerKVCache(first_layer.values, first_layer.keys)
    @test _ch02_captured_error() do
        GPTKVCache((first_layer, cross_reused_layer), 4, 2)
    end == "ArgumentError: GPT KV cache layers must use distinct storage"
end

@testset "KV cache prefill and incremental decode" begin
    rng = Xoshiro(20260713)
    model = GPTModel(
        13,
        16,
        2,
        2;
        max_seq_len=8,
        use_rope=true,
    )
    ps, st = Lux.setup(rng, model)

    prompt = reshape([1, 3, 5, 7], 4, 1)
    full_logits, _ = model(prompt, ps, st)

    cache = init_kv_cache(model; batch_size=1)
    cached_logits, cache, cached_state = prefill(model, ps, st, prompt, cache)

    @test isapprox(cached_logits, full_logits; atol=1.0f-5, rtol=1.0f-4)
    @test length(cache) == size(prompt, 1)
    @test all(layer_cache -> length(layer_cache) == length(cache), cache.layers)

    next_token = 9
    step_logits, cache, cached_state = decode_step(
        model,
        ps,
        cached_state,
        next_token,
        cache,
    )

    extended_prompt = vcat(prompt, reshape([next_token], 1, 1))
    extended_logits, _ = model(extended_prompt, ps, st)

    @test size(step_logits) == (model.vocab_size, 1, 1)
    @test isapprox(
        vec(step_logits[:, 1, 1]),
        vec(extended_logits[:, end, 1]);
        atol=1.0f-5,
        rtol=1.0f-4,
    )
    @test length(cache) == size(extended_prompt, 1)
end


@testset "Batched KV cache matches full forward" begin
    rng = Xoshiro(23)
    model = GPTModel(19, 16, 2, 2; max_seq_len=6, use_rope=true)
    ps, st = Lux.setup(rng, model)
    prompt = [1 2; 3 4; 5 6]

    full_logits, _ = model(prompt, ps, st)
    cache = init_kv_cache(model; batch_size=2)
    cached_logits, cache, cached_state = prefill(model, ps, st, prompt, cache)

    @test isapprox(cached_logits, full_logits; atol=1.0f-5, rtol=1.0f-4)

    next_tokens = [7, 8]
    step_logits, cache, _ = decode_step(
        model,
        ps,
        cached_state,
        next_tokens,
        cache,
    )
    extended_prompt = vcat(prompt, reshape(next_tokens, 1, 2))
    extended_logits, _ = model(extended_prompt, ps, st)

    @test size(step_logits) == (model.vocab_size, 1, 2)
    @test isapprox(
        step_logits[:, 1, :],
        extended_logits[:, end, :];
        atol=1.0f-5,
        rtol=1.0f-4,
    )
    @test length(cache) == 4
end

# A generic model need only support its original three-argument call.
# Track every window in a non-Lux state and always project all positions.
struct _Ch02WindowModel{M}
    model::M
    vocab_size::Int
    max_seq_len::Int
end

function (wrapper::_Ch02WindowModel)(tokens, ps, st)
    logits, state = wrapper.model(tokens, ps, st[1])
    return logits, (state, (st[2]..., size(logits, 2)))
end

@testset "GPT tail projection preserves sliding windows and generic models" begin
    model = GPTModel(17, 24, 3, 2; max_seq_len=6)
    ps, st = Lux.setup(Xoshiro(84), model)
    reference = _Ch02WindowModel(model, model.vocab_size, model.max_seq_len)
    for temperature in (0, 0.8)
        left, right = Xoshiro(9), Xoshiro(9)
        opts = (; max_new_tokens=5, temperature, top_k=8, top_p=0.85)
        prompt = [2, 4, 6, 8]
        expected, (expected_state, lengths) = generate(reference, ps, (st, ()), prompt;
                                                       opts..., rng=left)
        ids, state = generate(model, ps, st, prompt; opts..., rng=right)
        @test lengths == (4, 5, 6, 6, 6)
        @test ids == expected
        @test state == expected_state
        @test rand(left, UInt64) == rand(right, UInt64)
        @test prompt == [2, 4, 6, 8]
    end

    for n in (1, model.max_seq_len, model.max_seq_len + 2)
        prompt = collect(1:n)
        opts = (; max_new_tokens=1, temperature=0)
        expected, (_, lengths) = generate(reference, ps, (st, ()), prompt; opts...)
        @test only(lengths) == min(n, model.max_seq_len)
        @test first(generate(model, ps, st, prompt; opts...)) == expected
    end
    @test_throws ArgumentError generate(model, ps, st, Int[]; max_new_tokens=1)
    @test_throws ArgumentError generate(model, ps, st, [0, 1, 2, 3, 4, 5, 6]; max_new_tokens=1)
    ids, (_, lengths) = generate(reference, ps, (st, ()), collect(1:8);
                                max_new_tokens=5, temperature=0, on_token=_ -> :stop)
    @test lengths == (model.max_seq_len,)
    @test length(ids) == 9

    # A custom GPT output head may use the whole sequence to update its state.
    function custom_head(x, ps, st)
        logits, _ = model.lm_head(x, ps, st)
        return logits, (; positions=size(x, 2))
    end
    fields = fieldnames(typeof(model))
    function replace_layer(field, layer)
        raw = map(name -> name == field ? layer : getfield(model, name), fields)
        return GPTModel(raw...)
    end
    custom = replace_layer(:lm_head, custom_head)
    _, state = generate(custom, ps, st, [2, 4, 6]; max_new_tokens=1, temperature=0)
    @test state.lm_head.positions == 3

    # Even a Dense or LayerNorm can have a user-supplied activation.
    tokens = reshape([2, 4, 6], :, 1)
    for custom in (replace_layer(:lm_head, Lux.Dense(24, 17, tanh; use_bias=false)),
                   replace_layer(:final_norm, Lux.LayerNorm((24, 1), tanh; dims=1)),
                   replace_layer(:final_norm, Lux.LayerNorm((24, 1); dims=2)))
        @test _generation_forward(custom, tokens, ps, st) == custom(tokens, ps, st)
    end
end

@testset "KV-cached greedy generation matches eager generation" begin
    rng = Xoshiro(7)
    model = GPTModel(
        17,
        24,
        3,
        2;
        max_seq_len=12,
        use_rope=true,
    )
    ps, st = Lux.setup(rng, model)
    prompt = [2, 4, 6]

    eager_tokens, _ = generate(
        model,
        ps,
        st,
        prompt;
        max_new_tokens=5,
        temperature=0,
    )
    cached_tokens, _ = generate_cached(
        model,
        ps,
        st,
        prompt;
        max_new_tokens=5,
        temperature=0,
    )

    @test cached_tokens == eager_tokens
end

@testset "eager and cached generation share host sampling controls" begin
    model = GPTModel(17, 24, 3, 2; max_seq_len=12, use_rope=true)
    ps, st = Lux.setup(Xoshiro(7), model)
    prompt = [2, 4, 6]
    for (p, ratio) in ((0.6, 0.0), (1.0, 1.0), (0.95, 0.4))
        options = (; temperature=0.8, top_k=10, top_p=p, min_p=ratio)
        expected = copy(prompt)
        reference = Xoshiro(834)
        for _ in 1:5
            logits, _ = model(reshape(expected, :, 1), ps, st)
            _, probabilities = _sampling_distribution(logits[:, end, 1]; options...)
            push!(expected, _sample_categorical(reference, probabilities))
        end
        next_draw = rand(reference, UInt64)
        for decode in (generate, generate_cached)
            rng = Xoshiro(834)
            actual, _ = decode(model, ps, st, prompt; max_new_tokens=5, options..., rng)
            @test actual == expected
            @test rand(rng, UInt64) == next_draw
        end
    end
    for decode in (generate, generate_cached)
        fail = x -> error("invalid sampling controls should be rejected before inference")
        @test_throws ArgumentError decode(model, ps, st, prompt; max_new_tokens=2, device=fail, top_p=0)
        @test_throws ArgumentError decode(model, ps, st, prompt; max_new_tokens=2, device=fail, min_p=true)
    end
    @test_throws ArgumentError generate_cached(model, ps, st, prompt; max_new_tokens=typemax(Int))
end

# A stateful head emits scripted greedy IDs and counts invocations
# independently of the returned state.
function _ch02_scripted_model(script; vocab=7, max_seq_len=6)
    base = GPTModel(vocab, 8, 2, 1; max_seq_len)
    ps, initial = Lux.setup(Xoshiro(812), base)
    st = merge(initial, (; lm_head=(; step=0)))
    calls = Ref(0)
    function counting_head(x, ps, state)
        calls[] += 1
        step = state.step + 1
        scores = zeros(Float32, base.vocab_size, size(x, 2), size(x, 3))
        if script[step] isa Integer
            scores[script[step], :, :] .= 1
        else
            scores .= script[step]
        end
        return scores, (; step)
    end
    fields = map(name -> name === :lm_head ? counting_head : getfield(base, name),
                 fieldnames(typeof(base)))
    return GPTModel(fields...), ps, st, calls
end

@testset "Token stops and callbacks finish before another forward or draw" begin
    model, ps, st, calls = _ch02_scripted_model(1:7)
    prompt = [3, 5]  # Both IDs may stop new tokens, never the prompt.
    tokenizer = fit_tokenizer("abcdefg")
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for temperature in (0, 0.8)
            calls[] = 0
            seen = Int[]
            stops = Int32[5, 3, 3]
            observe(id) = (empty!(stops); push!(seen, id))
            rng, reference = Xoshiro(94), Xoshiro(94)
            tokens, state = run(model, ps, st, prompt; opts..., max_new_tokens=5,
                temperature, top_k=1, rng, stop_token_ids=stops, on_token=observe)
            @test tokens == [3, 5, 1, 2, 3]
            @test seen == [1, 2, 3]
            @test calls[] == state.lm_head.step == 3
            for _ in 1:(temperature == 0 ? 0 : 3)
                rand(reference, Float32)
            end
            @test rand(rng, UInt64) == rand(reference, UInt64)
        end

        # A callback can cancel a nontrivial sampled request at any token.
        rng, reference = Xoshiro(413), Xoshiro(413)
        sampling = (; temperature=0.9, top_k=5, top_p=0.95, min_p=0.1)
        expected = run(model, ps, st, prompt; opts..., sampling..., max_new_tokens=2,
                       rng=reference)
        calls[] = 0
        seen = Int[]
        cancel(id) = length(push!(seen, id)) == 2 ? :stop : false
        @test run(model, ps, st, prompt; opts..., sampling..., max_new_tokens=5,
                  rng, on_token=cancel) == expected
        @test calls[] == 2
        @test seen == first(expected)[3:end]
        @test rand(rng, UInt64) == rand(reference, UInt64)

        greedy = (; opts..., temperature=0, max_new_tokens=5)
        for ids in (Int32(1), (big(1), 4), Set([1, 6]), _Ch02OffsetArray([4, 1], (2,)))
            calls[] = 0
            text, state = run(model, ps, st, tokenizer, "ce"; greedy..., stop_token_ids=ids)
            @test text == "cea"
            @test calls[] == state.lm_head.step == 1
        end
        received = Int[]
        tokens, _ = run(model, ps, st, prompt; greedy..., stop_token_ids=Int[],
                        on_token=id -> push!(received, id))
        @test tokens == [3, 5, 1, 2, 3, 4, 5]
        @test received == [1, 2, 3, 4, 5]
        calls[] = 0
        fail = _ -> error("unexpected device transfer or callback")
        @test run(model, ps, st, prompt; opts..., max_new_tokens=0, device=fail,
                  on_token=fail, stop_token_ids=1) == (prompt, st)
        for invalid in (true, 0, 8, [1.0], (1, false), Set([big(typemax(Int)) + 1]),
                        "1", [1 2], 1:typemax(Int))
            @test_throws ArgumentError run(model, ps, st, prompt; greedy..., device=fail,
                                           stop_token_ids=invalid)
        end
        @test_throws ArgumentError run(model, ps, st, prompt; greedy..., device=fail,
                                       on_token=() -> nothing)
        if run === generate_cached
            @test_throws ArgumentError run(model, ps, st, prompt; opts..., max_new_tokens=6,
                                           device=fail, stop_token_ids=1)
        end
        @test calls[] == 0
        @test_throws ErrorException run(model, ps, st, prompt; greedy..., on_token=fail,
                                        stop_token_ids=1)
        @test calls[] == 1
    end
    @test prompt == [3, 5]
end

@testset "Overlapping stop sequences match the generated stream only" begin
    model, ps, st, calls = _ch02_scripted_model([1, 1, 1, 2, 3])
    prompt = [3, 5]
    tokenizer = fit_tokenizer("abcdefg")
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        # The first match starts at token two after a partial mismatch.
        # The prompt ends in 5, which must not trigger the first pattern.
        for temperature in (0, 0.8)
            calls[] = 0
            rng, reference = Xoshiro(94), Xoshiro(94)
            seen = Int[]
            patterns = [Int32[5, 1], Int32[1, 1, 2, 3], Int32[1, 1, 2]]
            function observe(id)
                if isempty(seen)
                    empty!(last(patterns))
                    empty!(patterns)
                end
                push!(seen, id)
            end
            ids, state = run(model, ps, st, prompt; opts..., max_new_tokens=5, temperature,
                top_k=1, rng, stop_token_sequences=patterns, stop_token_ids=3, on_token=observe)
            @test ids == [3, 5, 1, 1, 1, 2]
            @test seen == [1, 1, 1, 2]
            @test calls[] == state.lm_head.step == 4
            for _ in 1:(temperature == 0 ? 0 : 4)
                rand(reference, Float32)
            end
            @test rand(rng, UInt64) == rand(reference, UInt64)
        end

        greedy = (; opts..., max_new_tokens=5, temperature=0)
        text, _ = run(model, ps, st, tokenizer, "ce"; greedy...,
                      stop_token_sequences=((big(1), 2), _Ch02OffsetArray([2, 3], (2,))))
        @test text == "ceaaab"
        for (patterns, stop, n) in (((), nothing, 5), ([[2, 3, 4]], nothing, 5),
                                    ([[1]], nothing, 1), ([[2, 3]], 2, 4))
            calls[] = 0
            ids, _ = run(model, ps, st, prompt; greedy..., stop_token_sequences=patterns,
                         stop_token_ids=stop)
            @test length(ids) == n + length(prompt)
            @test calls[] == n
        end
        calls[] = 0
        _, state = run(model, ps, st, prompt; greedy..., stop_token_sequences=[[1, 2]],
                       on_token=_ -> :stop)
        @test calls[] == state.lm_head.step == 1

        calls[] = 0
        fail = _ -> error("unexpected device transfer or callback")
        @test run(model, ps, st, prompt; opts..., max_new_tokens=0, device=fail,
                  on_token=fail, stop_token_sequences=[[1]]) == (prompt, st)
        for invalid in (1, [1, 2], [Int[]], [1 2], ["a"], [[1 2]], [Set([1])], [[0]], [[1.0]],
                        [(1, false)], [[1], [8]], [[big(typemax(Int)) + 1]], [1:typemax(Int)])
            @test_throws ArgumentError run(model, ps, st, prompt; greedy..., device=fail,
                                           stop_token_sequences=invalid)
        end
        @test calls[] == 0
    end
    # Even a delimiter longer than a sliding model window can finish.
    wrapper = _Ch02WindowModel(model, model.vocab_size, 2)
    ids, (_, lengths) = generate(wrapper, ps, (st, ()), prompt; max_new_tokens=5,
                                 temperature=0, stop_token_sequences=[[1, 1, 2]])
    @test lengths == (2, 2, 2, 2)
    @test ids == [3, 5, 1, 1, 1, 2]
end

@testset "UTF-8 text callbacks stream only newly generated characters" begin
    byte = ByteTokenizer()
    eos = byte.special_tokens[:eos]
    script = vcat(encode(byte, "你"), eos, encode(byte, "🌍!"))
    model, ps, st, calls = _ch02_scripted_model(script; vocab=length(byte), max_seq_len=16)
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        seen, pieces = Int[], Tuple{Int,String}[]
        function stream(; prompt="x", kwargs...)
            empty!(seen)
            empty!(pieces)
            calls[] = 0
            return run(model, ps, st, byte, prompt; opts..., temperature=0,
                max_new_tokens=length(script), on_token=id -> push!(seen, id),
                on_text=s -> push!(pieces, (length(seen), s)), kwargs...)
        end
        text, state = stream(; stop_token_sequences=[script[3:8]], add_special_tokens=true)
        @test seen == script[1:8]
        @test pieces == [(3, "你"), (8, "🌍")]
        @test text == "x你🌍"
        @test calls[] == state.lm_head.step == 8
        @test first(stream(; stop_token_ids=eos, skip_special_tokens=false)) == "x你<|eos|>"
        @test pieces == [(3, "你"), (4, "<|eos|>")]
        @test first(stream(; stop_token_ids=eos)) == "x你"
        @test pieces == [(3, "你")]
        @test first(stream(; decode_errors=:strict)) == "x你🌍!"
        @test pieces == [(3, "你"), (8, "🌍"), (9, "!")]

        # A text stop sees the entire selected token, then prevents a new draw.
        reference, rng = Xoshiro(221), Xoshiro(221)
        sample = (; temperature=0.8, top_k=1)
        expected = run(model, ps, st, byte, "x"; opts..., sample..., max_new_tokens=3,
                       rng=reference)
        @test stream(; sample..., rng, on_text=s -> s == "你" ? :stop : nothing) == expected
        @test seen == script[1:3]
        @test calls[] == 3
        @test rand(rng, UInt64) == rand(reference, UInt64)

        # Flush any pending character once on every normal exit path.
        for ending in ((; max_new_tokens=2), (; stop_token_ids=script[2]),
                       (; stop_token_sequences=[script[1:2]]),
                       (; on_token=id -> (push!(seen, id); length(seen) == 2 ? :stop : nothing)))
            @test first(stream(; ending...)) == "x�"
            @test pieces == [(2, "�")]
            @test calls[] == 2
            @test_throws ArgumentError stream(; ending..., decode_errors=:strict)
            @test isempty(pieces) && calls[] == 2
        end
        @test stream(; max_new_tokens=0) == ("x", st)
        @test isempty(seen) && isempty(pieces) && calls[] == 0
        fail = _ -> error("unexpected transfer or notification")
        for invalid in ((; on_text=() -> nothing), (; on_token=() -> nothing),
                        (; decode_errors=:invalid))
            @test_throws ArgumentError stream(; device=fail, invalid...)
            @test calls[] == 0
        end
        @test_throws ErrorException stream(; on_text=fail)
        @test calls[] == 3
    end
end

@testset "Text streaming handles partial BPE tokens and prompt boundaries" begin
    byte = ByteTokenizer()
    # The first merged token represents ASCII followed by the first byte of 你.
    a, lead, mid, tail = encode(byte, "a你")
    bpe = ByteBPETokenizer(:none, byte.special_tokens, byte.special_token_strings, [(a, lead)])
    model, ps, st, calls = _ch02_scripted_model([length(bpe), mid, tail]; vocab=length(bpe))
    pieces = String[]
    greedy = (; max_new_tokens=3, temperature=0)
    @test first(generate(model, ps, st, bpe, "x"; greedy...,
                         on_text=s -> push!(pieces, s))) == "xa你"
    @test pieces == ["a", "你"]
    empty!(pieces)
    calls[] = 0
    @test first(generate_cached(model, ps, st, bpe, "x"; greedy...,
        on_text=s -> (push!(pieces, s); :stop))) == "xa�"
    @test pieces == ["a", "�"] && calls[] == 1
    model, ps, st, _ = _ch02_scripted_model([mid, tail]; vocab=length(byte))
    empty!(pieces)
    prompt = String(UInt8[lead-1])
    @test first(generate(model, ps, st, byte, prompt; temperature=0, max_new_tokens=2,
        decode_errors=:strict, on_text=s -> push!(pieces, s))) == "你"
    @test pieces == ["你"]

    # Hidden specials cannot turn a truncated prompt into streamed output.
    eos = byte.special_tokens[:eos]
    model, ps, st, _ = _ch02_scripted_model([eos, eos, mid, tail]; vocab=length(byte))
    for run in (generate, generate_cached)
        for ending in ((; max_new_tokens=2), (; stop_token_ids=eos), (; on_token=_ -> :stop))
            empty!(pieces)
            opts = (; greedy..., on_text=s -> push!(pieces, s), ending...)
            @test first(run(model, ps, st, byte, prompt; opts...)) == "�"
            @test isempty(pieces)
            @test_throws ArgumentError run(model, ps, st, byte, prompt; opts..., decode_errors=:strict)
            @test isempty(pieces)
        end
        @test first(run(model, ps, st, byte, prompt; temperature=0, max_new_tokens=4,
            decode_errors=:strict, on_text=s -> push!(pieces, s))) == "你"
        @test pieces == ["你"]
        empty!(pieces)
        for decode_errors in (:replace, :strict)
            @test first(run(model, ps, st, byte, prompt; temperature=0, max_new_tokens=4,
                decode_errors, stop_strings="你", on_text=s -> push!(pieces, s))) == ""
            @test isempty(pieces)
        end
        @test first(run(model, ps, st, byte, prompt; temperature=0, max_new_tokens=2,
            stop_strings="�", on_text=s -> push!(pieces, s))) == "�"
        @test isempty(pieces)
    end
end

@testset "An incomplete prompt cannot trigger a replacement-character stop" begin
    byte = ByteTokenizer()
    prompt = String(UInt8[0xe4])
    a = only(encode(byte, "A"))
    eos = byte.special_tokens[:eos]
    for script in ([a], [eos, eos, a])
        model, ps, st, _ = _ch02_scripted_model(script; vocab=length(byte))
        for run in (generate, generate_cached), stop_strings in (nothing, "�")
            pieces, seen = String[], Int[]
            opts = (; temperature=0, max_new_tokens=length(script), stop_strings,
                    on_text=s -> push!(pieces, s), on_token=id -> push!(seen, id))
            @test first(run(model, ps, st, byte, prompt; opts...)) == "�A"
            @test pieces == ["A"] && seen == script
            @test first(run(model, ps, st, byte, prompt; opts..., on_text=nothing,
                            on_token=id -> id == a ? :stop : nothing)) == "�A"
            empty!(pieces)
            @test_throws ArgumentError run(model, ps, st, byte, prompt; opts..., decode_errors=:strict)
            @test isempty(pieces)
        end
    end
end

@testset "Literal stops hide delimiters but retain the selected token and RNG state" begin
    byte = ByteTokenizer()
    eos = byte.special_tokens[:eos]
    script = vcat(encode(byte, "A你"), eos, encode(byte, "🌍!"))
    model, ps, st, calls = _ch02_scripted_model(script; vocab=length(byte), max_seq_len=16)
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        seen, pieces = Int[], String[]
        function stream(; kwargs...)
            empty!(seen)
            empty!(pieces)
            calls[] = 0
            return run(model, ps, st, byte, "x"; opts..., temperature=0,
                max_new_tokens=length(script), on_token=id -> push!(seen, id),
                on_text=s -> push!(pieces, s), kwargs...)
        end
        for decode_errors in (:replace, :strict)
            # Ignore the prompt boundary, skip EOS and choose the longest
            # delimiter when two of them finish on the same character.
            stops = ["xA", "🌍", "你🌍"]
            observe(id) = (empty!(stops); push!(seen, id))
            reference, rng = Xoshiro(222), Xoshiro(222)
            sample = (; temperature=0.8, top_k=1)
            _, expected = run(model, ps, st, byte, "x"; opts..., sample..., rng=reference,
                              max_new_tokens=9)
            text, state = stream(; sample..., rng, stop_strings=stops, decode_errors, on_token=observe)
            @test text == "xA"
            @test pieces == ["A"]
            @test seen == script[1:9]
            @test calls[] == 9 && state == expected
            @test rand(rng, UInt64) == rand(reference, UInt64)
        end
        @test first(stream(; stop_strings=("你🌍",), on_text=nothing)) == "xA"
        @test first(stream(; stop_strings="你<|eos|>", skip_special_tokens=false)) == "xA"
        @test seen == script[1:5]
        @test first(stream(; stop_strings=String[])) == "xA你🌍!"
        @test first(stream(; stop_strings="A", on_token=_ -> :stop)) == "x"
        @test isempty(pieces) && calls[] == 1
        for ending in ((; max_new_tokens=4), (; stop_token_ids=eos),
                       (; stop_token_sequences=[script[2:4]]), (; on_token=id -> id == eos ? :stop : nothing))
            @test first(stream(; stop_strings="你🌍", ending...)) == "xA你"
            @test pieces == ["A", "你"]
        end
        @test first(stream(; stop_strings="�", max_new_tokens=3)) == "xA"
        @test pieces == ["A"]
        @test_throws ArgumentError stream(; stop_strings="�", max_new_tokens=3, decode_errors=:strict)
        fail = _ -> error("unexpected device transfer")
        for bad in ("", String(UInt8[0xff]), ("ok", ""), Any["a", 1], 1, r".*")
            @test_throws ArgumentError stream(; stop_strings=bad, device=fail)
            @test calls[] == 0
        end
    end
end

@testset "Literal stops resolve overlapping prefixes and discard a BPE suffix" begin
    byte = ByteTokenizer()
    script = encode(byte, "ZabababacY")
    model, ps, st, _ = _ch02_scripted_model(script; vocab=length(byte), max_seq_len=3)
    pieces = String[]
    text, state = generate(model, ps, st, byte, "x"; temperature=0, max_new_tokens=10,
                            stop_strings=("ababac", "abac"), on_text=s -> push!(pieces, s))
    @test text == "xZab" && join(pieces) == "Zab"
    @test state.lm_head.step == 9

    # Merge aENDb plus the leading byte of 你 into one token. In strict
    # mode the hidden suffix must never reach the UTF-8 validator.
    a, e, n, d, b = encode(byte, "aENDb")
    lead = first(encode(byte, "你"))
    merges = [(a, e), (260, n), (261, d), (262, b), (263, lead)]
    bpe = ByteBPETokenizer(:none, byte.special_tokens, byte.special_token_strings, merges)
    token = length(bpe)
    model, ps, st, calls = _ch02_scripted_model([token, b]; vocab=length(bpe))
    for run in (generate, generate_cached)
        for decode_errors in (:strict, :replace)
            empty!(pieces)
            seen = Int[]
            text, state = run(model, ps, st, bpe, "x"; max_new_tokens=2, temperature=0,
                stop_strings=["ENDb", "ND"], decode_errors, on_token=id -> push!(seen, id),
                on_text=s -> push!(pieces, s))
            @test text == "xaE" && pieces == ["aE"]
            @test seen == [token] && state.lm_head.step == 1
        end
        empty!(pieces)
        calls[] = 0
        text, _ = run(model, ps, st, bpe, "x"; max_new_tokens=2, temperature=0,
                      stop_strings="ENDbX", on_text=s -> (push!(pieces, s); :stop))
        @test text == "xaENDb�" && join(pieces) == "aENDb�"
        @test calls[] == 1
    end
end

@testset "Generation details count actual tokens and distinguish simultaneous stops" begin
    model, ps, st, calls = _ch02_scripted_model(1:7)
    prompt = [3, 5]
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for (budget, id, sequences, cancel, reason, n) in (
            (0, 3, [[2, 3]], 3, :length, 0),
            (5, 7, [[6, 7]], 7, :length, 5),
            (5, 7, [[6, 7]], 2, :token_callback, 2),
            (5, 7, [[2, 3]], 3, :stop_sequence, 3),
            (3, 3, [[2, 3]], 3, :stop_token, 3),
        )
            seen = Int[]
            observe(id) = length(push!(seen, id)) == cancel ? :stop : nothing
            config = (; opts..., max_new_tokens=budget, temperature=0.8, top_k=1,
                       stop_token_ids=id, stop_token_sequences=sequences, on_token=observe)
            rng, reference = Xoshiro(223), Xoshiro(223)
            original = run(model, ps, st, prompt; config..., rng=reference)
            @test length(original) == 2 && seen == collect(1:n)
            empty!(seen)
            calls[] = 0
            ids, state, details = run(model, ps, st, prompt; config..., rng, return_details=true)
            @test (ids, state) == original
            @test details == (; stop_reason=reason, prompt_tokens=2, generated_tokens=n, total_tokens=2+n)
            @test calls[] == n && seen == collect(1:n)
            @test rand(rng, UInt64) == rand(reference, UInt64)
        end
        # No stream or text matcher is required to get details.
        text, _, details = run(model, ps, st, fit_tokenizer("abcdefg"), "ce";
            opts..., max_new_tokens=4, temperature=0, stop_token_ids=2, return_details=true)
        @test text == "ceab"
        @test details == (; stop_reason=:stop_token, prompt_tokens=2, generated_tokens=2, total_tokens=4)
    end
    _, _, details = generate(model, ps, st, fill(2, 11); max_new_tokens=2, temperature=0,
                             return_details=true)
    @test details == (; stop_reason=:length, prompt_tokens=11, generated_tokens=2, total_tokens=13)
end

@testset "Text generation details count hidden IDs without exposing hidden text" begin
    byte = ByteTokenizer()
    eos = byte.special_tokens[:eos]
    script = vcat(eos, encode(byte, "A你!"))
    model, ps, st, calls = _ch02_scripted_model(script; vocab=length(byte), max_seq_len=12)
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for (literal, id, sequence, cancel_token, cancel_text, budget, reason, n, expected) in (
            ("你", script[5], script[3:5], 5, true, 5, :stop_string, 5, "A"),
            ("?", script[5], script[3:5], 5, true, 5, :stop_token, 5, "A你"),
            ("?", 1, script[3:5], 5, true, 5, :stop_sequence, 5, "A你"),
            ("?", 1, [1], 5, true, 5, :token_callback, 5, "A你"),
            ("?", 1, [1], 0, true, 6, :text_callback, 5, "A你"),
            ("?", 1, [1], 1, false, 6, :token_callback, 1, ""),
            ("�", 1, [1], 0, false, 3, :stop_string, 3, "A"),
            ("你!", 1, [1], 0, true, 5, :length, 5, "A你"),
            ("?", 1, [1], 0, false, 0, :length, 0, ""),
        )
            pieces, seen = String[], Int[]
            observe(token) = length(push!(seen, token)) == cancel_token ? :stop : nothing
            emit(s) = (push!(pieces, s); cancel_text && s == "你" ? :stop : nothing)
            config = (; opts..., max_new_tokens=budget, add_special_tokens=true, temperature=0,
                       stop_strings=literal, stop_token_ids=id, stop_token_sequences=[sequence],
                       on_token=observe, on_text=emit)
            calls[] = 0
            text, state, details = run(model, ps, st, byte, "x"; config..., return_details=true)
            @test text == "x" * expected && join(pieces) == expected
            @test seen == script[1:n] && calls[] == state.lm_head.step == n
            @test details == (; stop_reason=reason, prompt_tokens=3, generated_tokens=n, total_tokens=3+n)
        end
    end

    # One sampled BPE token contains the visible prefix, stop and hidden suffix.
    a, b, c = encode(byte, "abc")
    bpe = ByteBPETokenizer(:none, byte.special_tokens, byte.special_token_strings, [(a, b), (260, c)])
    model, ps, st, _ = _ch02_scripted_model([length(bpe)]; vocab=length(bpe))
    text, _, details = generate_cached(model, ps, st, bpe, "x"; max_new_tokens=2,
        temperature=0, stop_strings="b", return_details=true)
    @test text == "xa"
    @test details == (; stop_reason=:stop_string, prompt_tokens=1, generated_tokens=1, total_tokens=2)
end

@testset "Minimum generation suppresses only explicit stop IDs before selection" begin
    model, ps, st, calls = _ch02_scripted_model(fill(1, 6))
    prompt = [3, 1]
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for temperature in (0, 0.7), m in (0, 2, 5)
            # IDs 1 and 2 are forbidden, so the first legal tied maximum is 3.
            stops = [1, 2, 1]
            seen = Int[]
            on_token(id) = (empty!(stops); push!(seen, id))
            rng, reference = Xoshiro(828), Xoshiro(828)
            calls[] = 0
            ids, state, details = run(model, ps, st, prompt; opts..., max_new_tokens=5,
                min_new_tokens=Int32(m), stop_token_ids=stops, temperature, top_k=1,
                top_p=0.02, min_p=1, on_token, return_details=true, rng)
            expected = m == 5 ? fill(3, 5) : [fill(3, m); 1]
            @test ids == [prompt; expected] && seen == expected
            @test state.lm_head.step == calls[] == length(expected)
            @test details == (; stop_reason=m == 5 ? :length : :stop_token,
                              prompt_tokens=2, generated_tokens=length(expected),
                              total_tokens=length(expected) + 2)
            if temperature > 0
                for _ in expected
                    rand(reference, Float32)
                end
            end
            @test rand(reference, UInt64) == rand(rng, UInt64)
        end
        basic = (; opts..., max_new_tokens=4, min_new_tokens=big(3), temperature=0)
        for stop_token_ids in (nothing, ())
            ids, _ = run(model, ps, st, prompt; basic..., stop_token_ids)
            @test ids == [prompt; 1; 1; 1; 1]
        end
        guard = (; basic..., stop_token_ids=1, return_details=true)
        seq, _, seq_details = run(model, ps, st, prompt; guard..., stop_token_sequences=[[2, 2]])
        @test seq == [prompt; 2; 2] && seq_details.stop_reason === :stop_sequence
        ids, _, d = run(model, ps, st, prompt; guard..., on_token=id -> :stop)
        @test ids == [prompt; 2] && d.stop_reason === :token_callback
        tokenizer = fit_tokenizer("abcdefg")
        for (stop_strings, cancel, expected, reason) in (
            ("bb", false, "", :stop_string), (nothing, true, "b", :text_callback),
            (nothing, false, "bbba", :stop_token))
            pieces = String[]
            emit(piece) = (push!(pieces, piece); cancel ? :stop : nothing)
            text, _, d = run(model, ps, st, tokenizer, "ca"; guard..., stop_strings, on_text=emit)
            @test text == "ca" * expected && join(pieces) == expected
            @test d.stop_reason === reason && d.generated_tokens == (cancel ? 1 : isnothing(stop_strings) ? 4 : 2)
        end
        calls[] = 0
        fail = x -> error("invalid minimum should fail before device transfer")
        for bad in (-1, 5, true, 1.0, nothing, big(typemax(Int)) + 1)
            @test_throws ArgumentError run(model, ps, st, prompt; basic..., min_new_tokens=bad, device=fail)
        end
        @test_throws ArgumentError run(model, ps, st, prompt; basic..., stop_token_ids=1:7, device=fail)
        @test_throws ArgumentError run(model, ps, st, prompt; basic..., max_new_tokens=0, device=fail)
        @test calls[] == 0
    end
    ids, _ = generate(model, ps, st, fill(1, 9); max_new_tokens=6, min_new_tokens=5,
                      stop_token_ids=Set([1]), temperature=0)
    @test ids == [fill(1, 9); fill(2, 5); 1]
end

@testset "Repetition adjusts distinct prompt and generated IDs before selection" begin
    # Repeating ID 1 twice in the prompt still reduces its score only once.
    positive = Float32[8, 6, 5, 1]
    model, ps, st, calls = _ch02_scripted_model(fill(positive, 5); vocab=4)
    negative = Float32[-2, -3, -5, -9]
    neg_model, neg_ps, neg_st, _ = _ch02_scripted_model(fill(negative, 5); vocab=4)
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for temperature in (0, 0.7)
            config = (; opts..., max_new_tokens=4, temperature, top_k=1, top_p=0.2, min_p=1,
                       return_details=true)
            plain = run(model, ps, st, [1, 1]; config...)
            @test run(model, ps, st, [1, 1]; config..., repetition_penalty=1) == plain
            @test first(plain) == [1, 1, 1, 1, 1, 1]
            rng, reference = Xoshiro(923), Xoshiro(923)
            calls[] = 0
            seen = Int[]
            ids, state, d = run(model, ps, st, [1, 1]; config..., rng, repetition_penalty=2,
                                on_token=id -> push!(seen, id), stop_token_sequences=[[3, 1]])
            @test seen == [2, 3, 1] && ids == [1, 1, 2, 3, 1]
            @test d.stop_reason === :stop_sequence && state.lm_head.step == d.generated_tokens == calls[] == 3
            temperature > 0 && foreach(_ -> rand(reference, Float32), seen)
            @test rand(rng, UInt64) == rand(reference, UInt64)
            # ID 3 would win on step two, but is ineligible until step three.
            masked, _, detail = run(model, ps, st, [1, 1]; config..., repetition_penalty=2,
                                    min_new_tokens=2, stop_token_ids=3)
            @test masked == [1, 1, 2, 1, 3] && detail.stop_reason === :stop_token
            encouraged, _, _ = run(model, ps, st, [2]; config..., repetition_penalty=1//2)
            @test encouraged == fill(2, 5)
            neg, _, _ = run(neg_model, neg_ps, neg_st, [1]; config..., repetition_penalty=2)
            @test neg == [1, 2, 1, 1, 1]
        end
        pieces, seen = String[], Int[]
        text, _, d = run(model, ps, st, fit_tokenizer("abcd"), "aa"; opts...,
            max_new_tokens=4, temperature=0, repetition_penalty=2, stop_strings="ca",
            on_text=s -> push!(pieces, s), on_token=id -> push!(seen, id), return_details=true)
        @test text == "aab" && join(pieces) == "b" && seen == [2, 3, 1]
        @test d.stop_reason === :stop_string && d.generated_tokens == 3
        calls[] = 0
        fail = _ -> error("invalid penalty reached device transfer")
        for invalid in (0, -1, true, Inf, NaN, nothing, "1.2", 1e-100, 1e100)
            @test_throws ArgumentError run(model, ps, st, [1]; opts..., max_new_tokens=1,
                                           repetition_penalty=invalid, device=fail)
        end
        @test_throws ArgumentError run(model, ps, st, [1]; opts..., max_new_tokens=0,
                                       repetition_penalty=0, device=fail)
        @test calls[] == 0
    end
    # The repeated ID has already fallen outside the active context.
    result, _ = generate(model, ps, st, [1; fill(4, 7)]; max_new_tokens=1,
                         repetition_penalty=2, temperature=0)
    @test last(result) == 2
end

@testset "Repetition protects aliased logits and respects hard suppression" begin
    function trial(scores; kwargs...)
        logits = reshape(scores, :, 1, 1)
        model = _Ch02WindowModel((x, ps, st) -> (logits, st), length(scores), 4)
        return first(generate(model, nothing, (nothing, ()), [1]; max_new_tokens=1,
                              device=identity, repetition_penalty=2, kwargs...))
    end
    for T in (Float16, BFloat16, Float32, Float64)
        scores = T[8, 6, 5]
        @test trial(scores; temperature=0) == [1, 2]
        @test trial(scores; temperature=0.8, top_k=1) == [1, 2]
        @test scores == T[8, 6, 5]
    end
    for temperature in (0, 1)
        cfg = (; temperature, top_k=1, min_new_tokens=1, stop_token_ids=1)
        @test trial(Float32[-floatmax(Float32), 2, 1]; cfg...) == [1, 2]
        @test trial(Float32[floatmax(Float32), 2, 1]; cfg..., repetition_penalty=0.5) == [1, 2]
        @test_throws ArgumentError trial(Float32[NaN, 2, 1]; cfg...)
        @test_throws ArgumentError trial(Float64[floatmax(Float64), 2, 1]; cfg...)
        rng, reference = Xoshiro(372), Xoshiro(372)
        @test_throws ArgumentError trial(Float32[-floatmax(Float32), 2, 1]; temperature, rng)
        @test rand(rng, UInt64) == rand(reference, UInt64)
    end
end

@testset "Presence and frequency use the requested prompt and token window" begin
    scores = Float32[10, 9, 8]
    model, ps, st, calls = _ch02_scripted_model(fill(scores, 5); vocab=3, max_seq_len=8)
    for (run, opts) in ((generate, (;)), (generate_cached, (; cache=:dynamic)),
                        (generate_cached, (; cache=:static)))
        for temperature in (0, 0.7)
            cfg = (; opts..., temperature, max_new_tokens=4, top_k=1, top_p=0.5, min_p=1)
            predict(prompt; kwargs...) = first(run(model, ps, st, prompt; cfg..., kwargs...))
            @test predict([1, 1]; presence_penalty=1.5) == [1, 1, 2, 1, 1, 1]
            @test predict([1, 1]; frequency_penalty=1.5) == [1, 1, 2, 3, 2, 1]
            @test predict([2, 2]; frequency_penalty=-1) == fill(2, 6)
            @test predict([2]; presence_penalty=-2) == fill(2, 5)
            @test predict([1, 1, 2]; presence_penalty=2, repetition_window=Int32(1)) ==
                  [1, 1, 2, 1, 2, 1, 2]
            @test predict([1, 1]; presence_penalty=1.5, penalize_prompt=false) ==
                  [1, 1, 1, 2, 1, 1]
            @test predict([1, 1]; repetition_penalty=2, frequency_penalty=1//4,
                          presence_penalty=1, repetition_window=typemax(Int)) ==
                  [1, 1, 2, 3, 1, 1]
            rng, reference = Xoshiro(17), Xoshiro(17)
            seen = Int[]
            calls[] = 0
            ids, state, details = run(model, ps, st, [1, 1]; cfg..., frequency_penalty=2,
                penalize_prompt=false, repetition_window=2, min_new_tokens=1, stop_token_ids=1,
                on_token=id -> push!(seen, id), return_details=true, rng)
            @test ids == [1, 1, 2, 1] && seen == [2, 1] && calls[] == state.lm_head.step == 2
            @test details.stop_reason === :stop_token && details.generated_tokens == 2
            temperature > 0 && foreach(_ -> rand(reference, Float32), seen)
            @test rand(rng, UInt64) == rand(reference, UInt64)
        end
        pieces = String[]
        text, _, d = run(model, ps, st, fit_tokenizer("abc"), "aa"; opts...,
            max_new_tokens=4, temperature=0, presence_penalty=1.5, penalize_prompt=false,
            repetition_window=2, stop_strings="ba", on_text=s -> push!(pieces, s), return_details=true)
        @test text == "aaa" && join(pieces) == "a"
        @test d.stop_reason === :stop_string && d.generated_tokens == 3
        calls[] = 0
        fail = _ -> error("invalid history control reached device transfer")
        for invalid in ((; presence_penalty=NaN), (; presence_penalty=2.01),
                        (; frequency_penalty=-2.01), (; frequency_penalty=1e-100),
                        (; repetition_window=0), (; repetition_window=true), (; penalize_prompt=1))
            @test_throws ArgumentError run(model, ps, st, [1]; opts..., max_new_tokens=1,
                                           invalid..., device=fail)
        end
        @test calls[] == 0
    end
end

@testset "KV cache validation" begin
    rng = Xoshiro(11)
    model = GPTModel(9, 8, 2, 1; max_seq_len=3, use_rope=true)
    ps, st = Lux.setup(rng, model)
    empty_cache = init_kv_cache(model)
    @test init_kv_cache(model; batch_size=BigInt(2)).batch_size == 2
    @test _ch02_captured_error() do
        init_kv_cache(model; batch_size=true)
    end == "ArgumentError: `batch_size` must be an integer"
    @test _ch02_captured_error() do
        init_kv_cache(model; batch_size=0)
    end == "ArgumentError: `batch_size` must be positive"
    @test _ch02_captured_error() do
        init_kv_cache(model; batch_size=big(typemax(Int)) + 1)
    end == "ArgumentError: `batch_size` is outside the host integer range"

    @test_throws ArgumentError decode_step(model, ps, st, 1, empty_cache)

    wrong_layer_count = GPTKVCache(
        (LayerKVCache(), LayerKVCache()),
        0,
        1,
    )
    @test _ch02_captured_error() do
        prefill(model, ps, st, [1], wrong_layer_count)
    end == "DimensionMismatch: cache layer count does not match model.num_layers"

    wrong_head_shape = (3, model.num_kv_heads, 1, 1)
    wrong_head_cache = GPTKVCache(
        (LayerKVCache(
            zeros(Float32, wrong_head_shape),
            ones(Float32, wrong_head_shape),
        ),),
        1,
        1,
    )
    @test _ch02_captured_error() do
        decode_step(model, ps, st, 1, wrong_head_cache)
    end ==
          "DimensionMismatch: layer 1 cache shape does not match model geometry"

    wrong_head_count_shape = (model.head_dim, 1, 1, 1)
    wrong_head_count_cache = GPTKVCache(
        (LayerKVCache(
            zeros(Float32, wrong_head_count_shape),
            ones(Float32, wrong_head_count_shape),
        ),),
        1,
        1,
    )
    @test _ch02_captured_error() do
        decode_step(model, ps, st, 1, wrong_head_count_cache)
    end ==
          "DimensionMismatch: layer 1 cache shape does not match model geometry"

    overlength_shape = (
        model.head_dim,
        model.num_kv_heads,
        model.max_seq_len + 1,
        1,
    )
    overlength_cache = GPTKVCache(
        (LayerKVCache(
            zeros(Float32, overlength_shape),
            ones(Float32, overlength_shape),
        ),),
        model.max_seq_len + 1,
        1,
    )
    @test _ch02_captured_error() do
        decode_step(model, ps, st, 1, overlength_cache)
    end ==
          "ArgumentError: cache position is outside 0:model.max_seq_len"

    _, full_cache, cached_state = prefill(model, ps, st, [1, 2, 3], empty_cache)
    @test_throws ArgumentError prefill(model, ps, cached_state, [1], full_cache)
    @test_throws ArgumentError decode_step(model, ps, cached_state, 4, full_cache)
    @test_throws ArgumentError generate_cached(
        model,
        ps,
        st,
        [1, 2];
        max_new_tokens=3,
        temperature=0,
    )
end

@testset "KV cache token ids require host-representable integers" begin
    rng = Xoshiro(20260830)
    model = GPTModel(13, 8, 2, 1; max_seq_len=4, use_rope=true)
    ps, st = Lux.setup(rng, model)

    _, int32_cache, _ = prefill(
        model,
        ps,
        st,
        Int32[1, 2],
        init_kv_cache(model),
    )
    @test length(int32_cache) == 2
    _, bigint_cache, bigint_state = prefill(
        model,
        ps,
        st,
        BigInt[1, 2],
        init_kv_cache(model),
    )
    @test length(bigint_cache) == 2
    _, decoded_cache, _ = decode_step(
        model,
        ps,
        bigint_state,
        BigInt(3),
        bigint_cache,
    )
    @test length(decoded_cache) == 3

    overflow = big(typemax(Int)) + 1
    for invalid in (
        Float64[1, 2],
        Bool[true, false],
        Char['\x01', '\x02'],
        BigInt[1, overflow],
    )
        @test_throws ArgumentError prefill(
            model,
            ps,
            st,
            invalid,
            init_kv_cache(model),
        )
    end
    for invalid in (true, Bool[true], Float64[3], Char['\x03'], BigInt[overflow])
        @test_throws ArgumentError decode_step(
            model,
            ps,
            bigint_state,
            invalid,
            bigint_cache,
        )
    end
end


@testset "Static KV cache keeps fixed storage and matches full forward" begin
    rng = Xoshiro(20260714)
    model = GPTModel(23, 24, 3, 2; max_seq_len=10, use_rope=true)
    ps, st = Lux.setup(rng, model)
    prompt = reshape([1, 4, 7, 10], 4, 1)

    cache = init_static_kv_cache(model; batch_size=1)
    key_buffers = map(layer -> layer.keys, cache.layers)
    value_buffers = map(layer -> layer.values, cache.layers)

    full_logits, _ = model(prompt, ps, st)
    cached_logits, cache, cached_state = prefill(model, ps, st, prompt, cache)

    @test isapprox(cached_logits, full_logits; atol=1.0f-5, rtol=1.0f-4)
    @test length(cache) == size(prompt, 1)
    @test all(
        layer -> size(layer.keys, 3) == model.max_seq_len,
        cache.layers,
    )
    @test all(
        index -> cache.layers[index].keys === key_buffers[index],
        eachindex(cache.layers),
    )
    @test all(
        index -> cache.layers[index].values === value_buffers[index],
        eachindex(cache.layers),
    )

    generated_context = vec(prompt)
    for next_token in (13, 16, 19)
        step_logits, cache, cached_state = decode_step(
            model,
            ps,
            cached_state,
            next_token,
            cache,
        )
        push!(generated_context, next_token)
        reference_logits, _ = model(
            reshape(generated_context, :, 1),
            ps,
            st,
        )

        @test isapprox(
            vec(step_logits[:, 1, 1]),
            vec(reference_logits[:, end, 1]);
            atol=1.0f-5,
            rtol=1.0f-4,
        )
        @test length(cache) == length(generated_context)
        @test all(
            index -> cache.layers[index].keys === key_buffers[index],
            eachindex(cache.layers),
        )
    end
end

@testset "Batched static KV cache matches full forward" begin
    rng = Xoshiro(20260715)
    model = GPTModel(29, 16, 2, 2; max_seq_len=8, use_rope=true)
    ps, st = Lux.setup(rng, model)
    prompt = [1 2; 3 4; 5 6]

    cache = init_static_kv_cache(model; batch_size=2)
    cached_logits, cache, cached_state = prefill(model, ps, st, prompt, cache)
    reference_logits, _ = model(prompt, ps, st)

    @test isapprox(cached_logits, reference_logits; atol=1.0f-5, rtol=1.0f-4)

    next_tokens = [7, 8]
    step_logits, cache, _ = decode_step(
        model,
        ps,
        cached_state,
        next_tokens,
        cache,
    )
    extended_prompt = vcat(prompt, reshape(next_tokens, 1, 2))
    extended_logits, _ = model(extended_prompt, ps, st)

    @test isapprox(
        step_logits[:, 1, :],
        extended_logits[:, end, :];
        atol=1.0f-5,
        rtol=1.0f-4,
    )
    @test length(cache) == 4
    @test all(layer -> size(layer.keys, 3) == 8, cache.layers)
end

@testset "Static KV cache validation" begin
    rng = Xoshiro(20260716)
    model = GPTModel(11, 8, 2, 1; max_seq_len=3, use_rope=true)
    ps, st = Lux.setup(rng, model)
    cache = init_static_kv_cache(model)
    wide_batch_cache = init_static_kv_cache(model; batch_size=Int128(1))
    @test wide_batch_cache.batch_size === 1
    @test_throws ArgumentError init_static_kv_cache(model; batch_size=true)
    @test_throws ArgumentError init_static_kv_cache(
        model;
        batch_size=big(typemax(Int)) + 1,
    )

    wrong_geometry_layer = StaticLayerKVCache(
        zeros(Float32, 2, 2, 3, 1),
        zeros(Float32, 2, 2, 3, 1),
    )
    wrong_geometry = StaticGPTKVCache((wrong_geometry_layer,), 0, 1, 3)
    @test_throws DimensionMismatch prefill(
        model,
        ps,
        st,
        [1],
        wrong_geometry,
    )
    @test all(iszero, wrong_geometry_layer.keys)
    @test all(iszero, wrong_geometry_layer.values)

    extra_layer = StaticLayerKVCache(
        ones(Float32, 2, 2, 3, 1),
        fill(2.0f0, 2, 2, 3, 1),
    )
    wrong_layer_count = StaticGPTKVCache(
        (wrong_geometry_layer, extra_layer),
        0,
        1,
        3,
    )
    @test_throws DimensionMismatch prefill(
        model,
        ps,
        st,
        [1],
        wrong_layer_count,
    )

    wrong_capacity_layer = StaticLayerKVCache(
        zeros(Float32, 4, 2, 2, 1),
        ones(Float32, 4, 2, 2, 1),
    )
    wrong_capacity = StaticGPTKVCache((wrong_capacity_layer,), 0, 1, 2)
    @test_throws DimensionMismatch prefill(
        model,
        ps,
        st,
        [1],
        wrong_capacity,
    )

    @test_throws ArgumentError decode_step(model, ps, st, 1, cache)
    _, cache, cached_state = prefill(model, ps, st, [1, 2, 3], cache)
    @test_throws ArgumentError prefill(model, ps, cached_state, [1], cache)
    @test_throws ArgumentError decode_step(model, ps, cached_state, 4, cache)
end
