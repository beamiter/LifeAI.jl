# Deterministic CPU vision transformer shared by Chapter 43 and media benchmarks.
using LifeAI: Qwen3VLVisionSpec

const _CH43_TINY_VISION_SPEC = Qwen3VLVisionSpec(
    4,              # depth
    8,              # hidden_size
    32,             # intermediate_size == hidden_size * merge_size^2
    2,              # num_heads
    3,              # in_channels
    2,              # patch_size
    2,              # temporal_patch_size
    2,              # spatial_merge_size
    6,              # out_hidden_size
    16,             # learned 4x4 position grid
    (0, 1, 2),      # exercise all three DeepStack mergers
    "gelu_pytorch_tanh",
)

function _ch43_values(::Type{T}, dimensions::Tuple, offset::Int; scale=0.02f0) where {T}
    values = Float32[
        scale * sin(0.173f0 * Float32(offset + index))
        for index in 1:prod(dimensions)
    ]
    return reshape(T.(values), dimensions)
end

function _ch43_norm(::Type{T}, width::Int, offset::Int) where {T}
    delta = vec(_ch43_values(Float32, (width,), offset; scale=0.01f0))
    return (;
        scale=T.(1.0f0 .+ delta),
        bias=T.(_ch43_values(Float32, (width,), offset + 10_000; scale=0.005f0)),
    )
end

function _ch43_merger(::Type{T}, spec, offset::Int; postshuffle_norm::Bool) where {T}
    merged_width = spec.hidden_size * spec.spatial_merge_size^2
    norm_width = postshuffle_norm ? merged_width : spec.hidden_size
    return (;
        postshuffle_norm,
        norm=_ch43_norm(T, norm_width, offset),
        fc1_weight=_ch43_values(T, (merged_width, merged_width), offset + 100),
        fc1_bias=vec(_ch43_values(T, (merged_width,), offset + 200)),
        fc2_weight=_ch43_values(
            T,
            (spec.out_hidden_size, merged_width),
            offset + 300,
        ),
        fc2_bias=vec(_ch43_values(T, (spec.out_hidden_size,), offset + 400)),
    )
end

function _ch43_tiny_parameters(::Type{T}) where {T}
    spec = _CH43_TINY_VISION_SPEC
    blocks = ntuple(spec.depth) do block_index
        offset = 1_000 * block_index
        (;
            norm1=_ch43_norm(T, spec.hidden_size, offset),
            norm2=_ch43_norm(T, spec.hidden_size, offset + 100),
            qkv_weight=_ch43_values(
                T,
                (3 * spec.hidden_size, spec.hidden_size),
                offset + 200,
            ),
            qkv_bias=vec(_ch43_values(T, (3 * spec.hidden_size,), offset + 300)),
            proj_weight=_ch43_values(
                T,
                (spec.hidden_size, spec.hidden_size),
                offset + 400,
            ),
            proj_bias=vec(_ch43_values(T, (spec.hidden_size,), offset + 500)),
            fc1_weight=_ch43_values(
                T,
                (spec.intermediate_size, spec.hidden_size),
                offset + 600,
            ),
            fc1_bias=vec(_ch43_values(T, (spec.intermediate_size,), offset + 700)),
            fc2_weight=_ch43_values(
                T,
                (spec.hidden_size, spec.intermediate_size),
                offset + 800,
            ),
            fc2_bias=vec(_ch43_values(T, (spec.hidden_size,), offset + 900)),
        )
    end
    return (;
        patch_weight=_ch43_values(T, (spec.hidden_size, 24), 10),
        patch_bias=vec(_ch43_values(T, (spec.hidden_size,), 20)),
        pos_embedding=_ch43_values(
            T,
            (spec.hidden_size, spec.num_position_embeddings),
            30,
        ),
        blocks,
        merger=_ch43_merger(T, spec, 20_000; postshuffle_norm=false),
        deepstack_mergers=ntuple(3) do index
            _ch43_merger(
                T,
                spec,
                30_000 + 1_000 * index;
                postshuffle_norm=true,
            )
        end,
        spec,
        source="deterministic-test-parameters",
    )
end
