using JSON3
using SHA: sha256
using FileIO
using ImageIO
using ColorTypes: Colorant, RGB, red, green, blue

"""
    Qwen3VLProcessorSpec

Frozen image-processor configuration for the official Qwen3-VL-2B checkpoint.
The same geometry and normalization fields drive both the raw-image path and
the already-normalized patchify boundary.
"""
function _qwen3_vl_processor_spec_float3(
    value,
    label::AbstractString;
    positive::Bool=false,
)
    value isa Tuple && length(value) == 3 || throw(ArgumentError(
        "$label must be a tuple of three numbers",
    ))
    return ntuple(3) do index
        entry = value[index]
        entry isa Real && !(entry isa Bool) || throw(ArgumentError(
            "$label[$index] must be a real number",
        ))
        resolved = try
            Float32(entry)
        catch error
            error isa InterruptException && rethrow()
            throw(ArgumentError(
                "$label[$index] must be finite at Float32 precision",
            ))
        end
        isfinite(resolved) || throw(ArgumentError(
            "$label[$index] must be finite at Float32 precision",
        ))
        positive && resolved <= 0 && throw(ArgumentError(
            "$label[$index] must be positive and finite at Float32 precision",
        ))
        resolved
    end
end

function _qwen3_vl_checked_mul(left::Int, right::Int, label)
    return try
        Base.Checked.checked_mul(left, right)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("$label exceeds the host integer range"))
    end
end

struct Qwen3VLProcessorSpec
    preprocessor_config_sha256::String
    processor_class::String
    image_processor_type::String
    min_pixels::Int
    max_pixels::Int
    patch_size::Int
    temporal_patch_size::Int
    merge_size::Int
    image_mean::NTuple{3,Float32}
    image_std::NTuple{3,Float32}

    function Qwen3VLProcessorSpec(
        preprocessor_config_sha256,
        processor_class,
        image_processor_type,
        min_pixels,
        max_pixels,
        patch_size,
        temporal_patch_size,
        merge_size,
        image_mean,
        image_std,
    )
        prefix = "Qwen3-VL processor"
        resolved_sha256 = _qwen3_spec_string(
            preprocessor_config_sha256,
            "$prefix preprocessor_config_sha256",
        )
        resolved_processor_class = _qwen3_spec_string(
            processor_class,
            "$prefix processor_class",
        )
        resolved_processor_type = _qwen3_spec_string(
            image_processor_type,
            "$prefix image_processor_type",
        )
        resolved_min_pixels = _qwen3_spec_positive_int(
            min_pixels,
            "$prefix min_pixels",
        )
        resolved_max_pixels = _qwen3_spec_positive_int(
            max_pixels,
            "$prefix max_pixels",
        )
        resolved_patch_size = _qwen3_spec_positive_int(
            patch_size,
            "$prefix patch_size",
        )
        resolved_temporal_patch_size = _qwen3_spec_positive_int(
            temporal_patch_size,
            "$prefix temporal_patch_size",
        )
        resolved_merge_size = _qwen3_spec_positive_int(
            merge_size,
            "$prefix merge_size",
        )
        resolved_image_mean = _qwen3_vl_processor_spec_float3(
            image_mean,
            "$prefix image_mean",
        )
        resolved_image_std = _qwen3_vl_processor_spec_float3(
            image_std,
            "$prefix image_std";
            positive=true,
        )
        resolved_min_pixels <= resolved_max_pixels || throw(ArgumentError(
            "$prefix min_pixels must not exceed max_pixels",
        ))
        resize_factor = _qwen3_vl_checked_mul(
            resolved_patch_size,
            resolved_merge_size,
            "$prefix resize factor",
        )
        minimum_aligned_area = Base.widemul(resize_factor, resize_factor)
        minimum_aligned_area <= resolved_max_pixels || throw(ArgumentError(
            "$prefix max_pixels must be at least resize factor squared " *
            "($minimum_aligned_area)",
        ))
        return new(
            resolved_sha256,
            resolved_processor_class,
            resolved_processor_type,
            resolved_min_pixels,
            resolved_max_pixels,
            resolved_patch_size,
            resolved_temporal_patch_size,
            resolved_merge_size,
            resolved_image_mean,
            resolved_image_std,
        )
    end
end

const _QWEN3_VL_PROCESSOR_SPEC = Qwen3VLProcessorSpec(
    "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "Qwen3VLProcessor",
    "Qwen2VLImageProcessorFast",
    65_536,
    16_777_216,
    16,
    2,
    2,
    (0.5f0, 0.5f0, 0.5f0),
    (0.5f0, 0.5f0, 0.5f0),
)

"""Return the immutable Qwen3-VL image-processor boundary specification."""
qwen3_vl_processor_spec() = _QWEN3_VL_PROCESSOR_SPEC

const _QWEN3_VL_VIDEO_PROCESSOR_SPEC = Qwen3VLProcessorSpec(
    "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "Qwen3VLProcessor",
    "Qwen3VLVideoProcessor",
    4_096,
    25_165_824,
    16,
    2,
    2,
    (0.5f0, 0.5f0, 0.5f0),
    (0.5f0, 0.5f0, 0.5f0),
)

"""Return the immutable Qwen3-VL video-processor boundary specification."""
qwen3_vl_video_processor_spec() = _QWEN3_VL_VIDEO_PROCESSOR_SPEC

_qwen3_vl_processor_sha256_file(path::AbstractString) = open(path, "r") do io
    bytes2hex(sha256(io))
end

function _qwen3_vl_exact_json_keys(value, expected, path, label)
    value isa JSON3.Object || throw(ArgumentError(
        "`$label` must be an object in $path",
    ))
    counts = Dict{String,Int}()
    for raw_key in keys(value)
        key = String(raw_key)
        counts[key] = get(counts, key, 0) + 1
    end
    actual = Set(keys(counts))
    required = Set(String(key) for key in expected)
    duplicates = sort!([
        key for (key, count) in counts if count > 1
    ])
    (actual == required && isempty(duplicates)) || begin
        missing = sort!(collect(setdiff(required, actual)))
        extra = sort!(collect(setdiff(actual, required)))
        details = String[]
        isempty(missing) || push!(details, "missing: " * join(missing, ", "))
        isempty(extra) || push!(details, "unexpected: " * join(extra, ", "))
        isempty(duplicates) || push!(details, "duplicate: " * join(duplicates, ", "))
        throw(ArgumentError(
            "invalid fields in `$label` in $path ($(join(details, "; ")))",
        ))
    end
    return value
end

function _qwen3_vl_processor_int(value, label, path)
    value isa Integer && !(value isa Bool) || throw(ArgumentError(
        "`$label` must be an integer in $path",
    ))
    result = try
        Int(value)
    catch
        throw(ArgumentError("`$label` is outside the host integer range in $path"))
    end
    result > 0 || throw(ArgumentError("`$label` must be positive in $path"))
    return result
end

function _qwen3_vl_processor_string(value, label, path)
    value isa AbstractString || throw(ArgumentError(
        "`$label` must be a string in $path",
    ))
    return String(value)
end

function _qwen3_vl_processor_triplet(value, label, path)
    value isa JSON3.Array || throw(ArgumentError(
        "`$label` must be an array in $path",
    ))
    length(value) == 3 || throw(ArgumentError(
        "`$label` must contain exactly three channel values in $path",
    ))
    return ntuple(3) do index
        entry = value[index]
        entry isa Real && !(entry isa Bool) || throw(ArgumentError(
            "`$label[$index]` must be numeric in $path",
        ))
        result = Float32(entry)
        isfinite(result) || throw(ArgumentError(
            "`$label[$index]` must be finite in $path",
        ))
        result
    end
end

function _qwen3_vl_processor_matches_vision(
    processor::Qwen3VLProcessorSpec,
    vision::Qwen3VLVisionSpec,
)
    return vision.in_channels == length(processor.image_mean) &&
        vision.patch_size == processor.patch_size &&
        vision.temporal_patch_size == processor.temporal_patch_size &&
        vision.spatial_merge_size == processor.merge_size
end

"""
    load_hf_qwen3_vl_processor_config(path, vision_spec)

Strictly parse the frozen `preprocessor_config.json`, verify its SHA-256 and
all supported fields, and require its patch geometry to match
`Qwen3VLVisionSpec`. The returned value is the immutable
`Qwen3VLProcessorSpec`; this function does not construct a PNG/JPEG decoder,
resizer, or chat processor.
"""
function load_hf_qwen3_vl_processor_config(
    path::AbstractString,
    vision_spec::Qwen3VLVisionSpec,
)
    config = _json_object(path)
    _qwen3_vl_exact_json_keys(
        config,
        (
            "size",
            "patch_size",
            "temporal_patch_size",
            "merge_size",
            "image_mean",
            "image_std",
            "processor_class",
            "image_processor_type",
        ),
        path,
        "preprocessor config",
    )

    size_config = _json_required(config, "size", path)
    _qwen3_vl_exact_json_keys(
        size_config,
        ("shortest_edge", "longest_edge"),
        path,
        "size",
    )

    parsed = Qwen3VLProcessorSpec(
        qwen3_vl_processor_spec().preprocessor_config_sha256,
        _qwen3_vl_processor_string(
            _json_required(config, "processor_class", path),
            "processor_class",
            path,
        ),
        _qwen3_vl_processor_string(
            _json_required(config, "image_processor_type", path),
            "image_processor_type",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(size_config, "shortest_edge", path),
            "size.shortest_edge",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(size_config, "longest_edge", path),
            "size.longest_edge",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "patch_size", path),
            "patch_size",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "temporal_patch_size", path),
            "temporal_patch_size",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "merge_size", path),
            "merge_size",
            path,
        ),
        _qwen3_vl_processor_triplet(
            _json_required(config, "image_mean", path),
            "image_mean",
            path,
        ),
        _qwen3_vl_processor_triplet(
            _json_required(config, "image_std", path),
            "image_std",
            path,
        ),
    )

    frozen = qwen3_vl_processor_spec()
    parsed.processor_class == frozen.processor_class || throw(ArgumentError(
        "unsupported Qwen3-VL processor_class $(repr(parsed.processor_class)); " *
        "expected $(repr(frozen.processor_class))",
    ))
    parsed.image_processor_type == frozen.image_processor_type || throw(ArgumentError(
        "unsupported Qwen3-VL image_processor_type " *
        "$(repr(parsed.image_processor_type)); expected " *
        "$(repr(frozen.image_processor_type))",
    ))
    parsed.min_pixels == frozen.min_pixels || throw(ArgumentError(
        "Qwen3-VL shortest_edge must be $(frozen.min_pixels); got $(parsed.min_pixels)",
    ))
    parsed.max_pixels == frozen.max_pixels || throw(ArgumentError(
        "Qwen3-VL longest_edge must be $(frozen.max_pixels); got $(parsed.max_pixels)",
    ))
    parsed.patch_size == frozen.patch_size || throw(ArgumentError(
        "Qwen3-VL patch_size must be $(frozen.patch_size); got $(parsed.patch_size)",
    ))
    parsed.temporal_patch_size == frozen.temporal_patch_size || throw(ArgumentError(
        "Qwen3-VL temporal_patch_size must be $(frozen.temporal_patch_size); " *
        "got $(parsed.temporal_patch_size)",
    ))
    parsed.merge_size == frozen.merge_size || throw(ArgumentError(
        "Qwen3-VL merge_size must be $(frozen.merge_size); got $(parsed.merge_size)",
    ))
    parsed.image_mean == frozen.image_mean || throw(ArgumentError(
        "Qwen3-VL image_mean must be $(frozen.image_mean); got $(parsed.image_mean)",
    ))
    parsed.image_std == frozen.image_std || throw(ArgumentError(
        "Qwen3-VL image_std must be $(frozen.image_std); got $(parsed.image_std)",
    ))
    _qwen3_vl_processor_matches_vision(parsed, vision_spec) || throw(ArgumentError(
        "Qwen3-VL processor patch geometry does not match the vision architecture",
    ))

    actual_sha256 = _qwen3_vl_processor_sha256_file(path)
    actual_sha256 == frozen.preprocessor_config_sha256 || throw(ArgumentError(
        "Qwen3-VL preprocessor config checksum mismatch: expected " *
        "$(frozen.preprocessor_config_sha256), computed $actual_sha256",
    ))
    return frozen
end

load_hf_qwen3_vl_processor_config(
    path::AbstractString;
    vision_spec::Qwen3VLVisionSpec=qwen3_vl_checkpoint_spec().vision,
) = load_hf_qwen3_vl_processor_config(path, vision_spec)

function _qwen3_vl_positive_host_int(value, label)
    value isa Integer && !(value isa Bool) || throw(ArgumentError(
        "$label must be an integer",
    ))
    result = try
        Int(value)
    catch
        throw(ArgumentError("$label is outside the host integer range"))
    end
    result > 0 || throw(ArgumentError("$label must be positive"))
    return result
end

"""
    qwen3_vl_smart_resize(height, width; spec=qwen3_vl_processor_spec())

Return the `(height, width)` selected by the official Qwen3-VL image resize
policy. Rounding to the patch/merge factor uses round-to-nearest with ties to
even, matching Python's `round`; over-budget dimensions use `floor` and
under-budget dimensions use `ceil`.
"""
function qwen3_vl_smart_resize(
    height,
    width;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    factor=nothing,
    min_pixels=nothing,
    max_pixels=nothing,
)
    height_int = _qwen3_vl_positive_host_int(height, "height")
    width_int = _qwen3_vl_positive_host_int(width, "width")
    factor_int = _qwen3_vl_positive_host_int(
        factor === nothing ?
            _qwen3_vl_checked_mul(spec.patch_size, spec.merge_size, "resize factor") :
            factor,
        "factor",
    )
    min_pixels_int = _qwen3_vl_positive_host_int(
        min_pixels === nothing ? spec.min_pixels : min_pixels,
        "min_pixels",
    )
    max_pixels_int = _qwen3_vl_positive_host_int(
        max_pixels === nothing ? spec.max_pixels : max_pixels,
        "max_pixels",
    )
    min_pixels_int <= max_pixels_int || throw(ArgumentError(
        "min_pixels must not exceed max_pixels",
    ))
    minimum_resized_pixels = Base.widemul(factor_int, factor_int)
    minimum_resized_pixels <= max_pixels_int || throw(ArgumentError(
        "max_pixels must be at least factor squared " *
        "($minimum_resized_pixels)",
    ))

    longer = max(height_int, width_int)
    shorter = min(height_int, width_int)
    widemul(shorter, 200) >= longer || throw(ArgumentError(
        "absolute aspect ratio must not exceed 200; got " *
        "$(Float64(longer) / Float64(shorter))",
    ))

    # `RoundNearest` is Julia's ties-to-even rounding mode, matching Python's
    # integer `round` used by the reference processor. A widened host integer
    # carries a rounded typemax(Int) dimension until the budget branch shrinks
    # it back into a provably representable output.
    wide_type = widen(Int)
    height_quanta = round(
        wide_type,
        Float64(height_int) / Float64(factor_int),
        RoundNearest,
    )
    width_quanta = round(
        wide_type,
        Float64(width_int) / Float64(factor_int),
        RoundNearest,
    )
    rounded_height = height_quanta * factor_int
    rounded_width = width_quanta * factor_int

    rounded_pixels = rounded_height * rounded_width
    original_pixels = Float64(Base.widemul(height_int, width_int))
    if rounded_pixels > max_pixels_int
        beta = sqrt(original_pixels / Float64(max_pixels_int))
        height_quanta = floor(
            Int,
            Float64(height_int) / beta / Float64(factor_int),
        )
        width_quanta = floor(
            Int,
            Float64(width_int) / beta / Float64(factor_int),
        )
        resized_height = max(
            factor_int,
            _qwen3_vl_checked_mul(height_quanta, factor_int, "resized height"),
        )
        resized_width = max(
            factor_int,
            _qwen3_vl_checked_mul(width_quanta, factor_int, "resized width"),
        )
    elseif rounded_pixels < min_pixels_int
        beta = sqrt(Float64(min_pixels_int) / original_pixels)
        height_quanta = ceil(
            Int,
            Float64(height_int) * beta / Float64(factor_int),
        )
        width_quanta = ceil(
            Int,
            Float64(width_int) * beta / Float64(factor_int),
        )
        resized_height = _qwen3_vl_checked_mul(
            height_quanta,
            factor_int,
            "resized height",
        )
        resized_width = _qwen3_vl_checked_mul(
            width_quanta,
            factor_int,
            "resized width",
        )
    else
        resized_height = Int(rounded_height)
        resized_width = Int(rounded_width)
    end

    (resized_height > 0 && resized_width > 0) || throw(ArgumentError(
        "resize policy produced a non-positive dimension",
    ))
    final_pixels = Base.widemul(resized_height, resized_width)
    min_pixels_int <= final_pixels <= max_pixels_int || throw(ArgumentError(
        "resize policy cannot satisfy pixel budget " *
        "[$min_pixels_int, $max_pixels_int] at factor $factor_int; " *
        "produced $resized_height × $resized_width = $final_pixels pixels",
    ))
    return resized_height, resized_width
end

qwen3_vl_smart_resize(
    height,
    width,
    spec::Qwen3VLProcessorSpec,
) = qwen3_vl_smart_resize(height, width; spec)

"""
    qwen3_vl_image_grid(height, width; spec=qwen3_vl_processor_spec())

Apply the frozen smart-resize policy and return the image patch grid as
`(grid_t, grid_h, grid_w)`. A single image is temporally broadcast to one
temporal patch, so `grid_t == 1`.
"""
function qwen3_vl_image_grid(
    height,
    width;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    resized_height, resized_width = qwen3_vl_smart_resize(
        height,
        width;
        spec,
    )
    resized_height % spec.patch_size == 0 || throw(ArgumentError(
        "resized height must be divisible by patch_size",
    ))
    resized_width % spec.patch_size == 0 || throw(ArgumentError(
        "resized width must be divisible by patch_size",
    ))
    grid_h = resized_height ÷ spec.patch_size
    grid_w = resized_width ÷ spec.patch_size
    (grid_h % spec.merge_size == 0 && grid_w % spec.merge_size == 0) ||
        throw(ArgumentError(
            "image patch grid must be divisible by merge_size",
        ))
    return (1, grid_h, grid_w)
end

qwen3_vl_image_grid(
    height,
    width,
    spec::Qwen3VLProcessorSpec,
) = qwen3_vl_image_grid(height, width; spec)

qwen3_vl_image_grid(
    dimensions::Tuple{Any,Any};
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
) = qwen3_vl_image_grid(dimensions[1], dimensions[2]; spec)

function _qwen3_vl_image_grid_tuple(grid)
    (grid isa Tuple || grid isa AbstractVector) || throw(ArgumentError(
        "image grid must be a three-element tuple or vector",
    ))
    length(grid) == 3 || throw(ArgumentError(
        "image grid must contain exactly (grid_t, grid_h, grid_w)",
    ))
    return ntuple(index ->
        _qwen3_vl_positive_host_int(grid[index], "image grid[$index]"), 3)
end

"""
    qwen3_vl_image_token_count(grid; spec=qwen3_vl_processor_spec())

Return the number of spatially merged visual tokens represented by a strict
single-image `(grid_t, grid_h, grid_w)` patch grid.
"""
function qwen3_vl_image_token_count(
    grid;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    grid_t, grid_h, grid_w = _qwen3_vl_image_grid_tuple(grid)
    grid_t == 1 || throw(ArgumentError(
        "an image grid must have grid_t == 1; got $grid_t",
    ))
    (grid_h % spec.merge_size == 0 && grid_w % spec.merge_size == 0) ||
        throw(ArgumentError(
            "image grid height and width must be divisible by merge_size",
        ))
    merged_h = grid_h ÷ spec.merge_size
    merged_w = grid_w ÷ spec.merge_size
    return _qwen3_vl_checked_mul(merged_h, merged_w, "image token count")
end

qwen3_vl_image_token_count(
    grid,
    spec::Qwen3VLProcessorSpec,
) = qwen3_vl_image_token_count(grid; spec)

function qwen3_vl_image_token_count(
    height,
    width;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    return qwen3_vl_image_token_count(
        qwen3_vl_image_grid(height, width; spec);
        spec,
    )
end

qwen3_vl_image_token_count(
    height,
    width,
    spec::Qwen3VLProcessorSpec,
) = qwen3_vl_image_token_count(height, width; spec)

"""
    qwen3_vl_patchify(image; spec=qwen3_vl_processor_spec())

Patchify an already resized and normalized, one-based `C×H×W` floating-point
image. The result has LifeAI layout
`(C * temporal_patch_size * patch_size^2, total_patches)`.

Columns follow the official Qwen processor's merge-group order: outer merge
group height/width first, then the within-group height/width coordinates.
Feature rows follow channel, temporal, patch-height, patch-width order. The
single image is broadcast across the temporal patch exactly as in the
reference image processor.
"""
function qwen3_vl_patchify(
    image::AbstractArray;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    ndims(image) == 3 || throw(ArgumentError(
        "Qwen3-VL patchify expects a C×H×W image; got $(ndims(image)) dimensions",
    ))
    all(dimension -> axes(image, dimension) == Base.OneTo(size(image, dimension)), 1:3) ||
        throw(ArgumentError("Qwen3-VL patchify requires one-based image axes"))
    eltype(image) <: AbstractFloat || throw(ArgumentError(
        "Qwen3-VL patchify expects an already normalized floating-point image",
    ))

    channels, height, width = size(image)
    channels == length(spec.image_mean) || throw(ArgumentError(
        "Qwen3-VL patchify expects $(length(spec.image_mean)) channels; got $channels",
    ))
    factor = _qwen3_vl_checked_mul(
        spec.patch_size,
        spec.merge_size,
        "patch/merge factor",
    )
    (height > 0 && width > 0) || throw(ArgumentError(
        "Qwen3-VL patchify image dimensions must be positive",
    ))
    height % spec.patch_size == 0 || throw(ArgumentError(
        "image height must be divisible by patch_size=$(spec.patch_size)",
    ))
    width % spec.patch_size == 0 || throw(ArgumentError(
        "image width must be divisible by patch_size=$(spec.patch_size)",
    ))
    (height % factor == 0 && width % factor == 0) || throw(ArgumentError(
        "image height and width must be divisible by " *
        "patch_size * merge_size = $factor",
    ))

    grid_h = height ÷ spec.patch_size
    grid_w = width ÷ spec.patch_size
    group_grid_h = grid_h ÷ spec.merge_size
    group_grid_w = grid_w ÷ spec.merge_size
    total_patches = _qwen3_vl_checked_mul(grid_h, grid_w, "total patch count")
    patch_area = _qwen3_vl_checked_mul(
        spec.patch_size,
        spec.patch_size,
        "patch area",
    )
    temporal_patch_area = _qwen3_vl_checked_mul(
        spec.temporal_patch_size,
        patch_area,
        "temporal patch area",
    )
    feature_width = _qwen3_vl_checked_mul(
        channels,
        temporal_patch_area,
        "flattened patch width",
    )
    # Geometry is constant-time metadata. Reject it before traversing a
    # potentially lazy image, while retaining the finite scan before allocation.
    all(isfinite, image) || throw(ArgumentError(
        "Qwen3-VL patchify input must contain only finite values",
    ))
    flattened = Matrix{eltype(image)}(undef, feature_width, total_patches)

    patch_index = 0
    @inbounds for group_h in 0:(group_grid_h - 1)
        for group_w in 0:(group_grid_w - 1)
            for merge_h in 0:(spec.merge_size - 1)
                for merge_w in 0:(spec.merge_size - 1)
                    patch_index += 1
                    patch_h = group_h * spec.merge_size + merge_h
                    patch_w = group_w * spec.merge_size + merge_w
                    feature_index = 0
                    for channel in 1:channels
                        for _ in 1:spec.temporal_patch_size
                            for inner_h in 1:spec.patch_size
                                source_h = patch_h * spec.patch_size + inner_h
                                for inner_w in 1:spec.patch_size
                                    source_w = patch_w * spec.patch_size + inner_w
                                    feature_index += 1
                                    flattened[feature_index, patch_index] =
                                        image[channel, source_h, source_w]
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    patch_index == total_patches || error(
        "internal Qwen3-VL patch ordering error: emitted $patch_index of $total_patches patches",
    )
    return flattened
end

qwen3_vl_patchify(
    image::AbstractArray,
    spec::Qwen3VLProcessorSpec,
) = qwen3_vl_patchify(image; spec)

function _validate_qwen3_vl_processed_image(
    pixel_values,
    grid_thw,
    original_size,
    resized_size,
    spec,
)
    all(
        dimension -> axes(pixel_values, dimension) ==
            Base.OneTo(size(pixel_values, dimension)),
        1:2,
    ) || throw(ArgumentError(
        "Qwen3-VL processed pixel_values must use one-based axes",
    ))
    eltype(pixel_values) <: AbstractFloat || throw(ArgumentError(
        "Qwen3-VL processed pixel_values must contain floating-point values",
    ))
    eltype(grid_thw) <: Integer && !(eltype(grid_thw) <: Bool) ||
        throw(ArgumentError(
            "Qwen3-VL processed grid_thw must contain non-Boolean integers",
        ))
    grid_thw isa StridedMatrix || throw(ArgumentError(
        "Qwen3-VL processed grid_thw must be a host-resident StridedMatrix",
    ))
    all(
        dimension -> axes(grid_thw, dimension) ==
            Base.OneTo(size(grid_thw, dimension)),
        1:2,
    ) || throw(ArgumentError(
        "Qwen3-VL processed grid_thw must use one-based axes",
    ))
    size(grid_thw) == (3, 1) || throw(DimensionMismatch(
        "Qwen3-VL processed grid_thw must have shape (3, 1)",
    ))

    expected_resized = qwen3_vl_smart_resize(original_size...; spec)
    resized_size == expected_resized || throw(DimensionMismatch(
        "Qwen3-VL processed resized_size must be $expected_resized; " *
        "got $resized_size",
    ))
    expected_grid = qwen3_vl_image_grid(original_size; spec)
    actual_grid = _qwen3_vl_image_grid_tuple(view(grid_thw, :, 1))
    actual_grid == expected_grid || throw(DimensionMismatch(
        "Qwen3-VL processed grid_thw must describe $expected_grid; " *
        "got $actual_grid",
    ))

    patch_area = _qwen3_vl_checked_mul(
        spec.patch_size,
        spec.patch_size,
        "Qwen3-VL processed patch area",
    )
    temporal_patch_area = _qwen3_vl_checked_mul(
        spec.temporal_patch_size,
        patch_area,
        "Qwen3-VL processed temporal patch area",
    )
    patch_width = _qwen3_vl_checked_mul(
        length(spec.image_mean),
        temporal_patch_area,
        "Qwen3-VL processed patch width",
    )
    grid_area = _qwen3_vl_checked_mul(
        expected_grid[2],
        expected_grid[3],
        "Qwen3-VL processed grid area",
    )
    patch_count = _qwen3_vl_checked_mul(
        expected_grid[1],
        grid_area,
        "Qwen3-VL processed patch count",
    )
    expected_shape = (patch_width, patch_count)
    size(pixel_values) == expected_shape || throw(DimensionMismatch(
        "Qwen3-VL processed pixel_values must have shape $expected_shape; " *
        "got $(size(pixel_values))",
    ))
    all(isfinite, pixel_values) || throw(ArgumentError(
        "Qwen3-VL processed pixel_values must be finite",
    ))
    return nothing
end

"""Decoded RGB image plus the exact tensors consumed by the vision tower."""
struct Qwen3VLProcessedImage{P,G}
    pixel_values::P
    grid_thw::G
    original_size::Tuple{Int,Int}
    resized_size::Tuple{Int,Int}

    function Qwen3VLProcessedImage(
        pixel_values::AbstractMatrix,
        grid_thw::AbstractMatrix,
        original_size::Tuple{Int,Int},
        resized_size::Tuple{Int,Int};
        spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
    )
        _validate_qwen3_vl_processed_image(
            pixel_values,
            grid_thw,
            original_size,
            resized_size,
            spec,
        )
        return new{typeof(pixel_values),typeof(grid_thw)}(
            pixel_values,
            grid_thw,
            original_size,
            resized_size,
        )
    end
end

function _qwen3_vl_rgb_hwc(image::AbstractArray{UInt8,3}, layout::Symbol)
    layout in (:hwc, :chw) || throw(ArgumentError(
        "Qwen3-VL image layout must be :hwc or :chw",
    ))
    if layout === :hwc
        size(image, 3) == 3 || throw(DimensionMismatch(
            "Qwen3-VL HWC image must contain exactly three RGB channels",
        ))
        return Array(image)
    end
    size(image, 1) == 3 || throw(DimensionMismatch(
        "Qwen3-VL CHW image must contain exactly three RGB channels",
    ))
    return permutedims(image, (2, 3, 1))
end

function _qwen3_vl_decoded_rgb_channels(pixel)
    if pixel isa Colorant
        converted = convert(RGB{Float32}, pixel)
        return (red(converted), green(converted), blue(converted))
    elseif pixel isa Bool
        value = pixel ? 1.0f0 : 0.0f0
        return (value, value, value)
    elseif pixel isa Unsigned
        value = Float32(Float64(pixel) / Float64(typemax(typeof(pixel))))
        return (value, value, value)
    elseif pixel isa Real && !(pixel isa Integer)
        value = Float32(pixel)
        return (value, value, value)
    end
    throw(ArgumentError(
        "decoded image pixels must be colorants or normalized grayscale values",
    ))
end

function _qwen3_vl_decode_rgb(path::AbstractString)
    isfile(path) || throw(ArgumentError("image file does not exist: $path"))
    decoded = FileIO.load(path)
    ndims(decoded) == 2 || throw(ArgumentError(
        "decoded Qwen3-VL image must be a two-dimensional pixel array",
    ))
    height, width = size(decoded)
    (height > 0 && width > 0) || throw(ArgumentError(
        "decoded Qwen3-VL image must not be empty",
    ))
    output = Array{UInt8}(undef, height, width, 3)
    @inbounds for row in 1:height, column in 1:width
        # ColorTypes conversion duplicates gray channels and deliberately drops
        # alpha, matching PIL's RGB conversion used by the frozen processor.
        channels = _qwen3_vl_decoded_rgb_channels(decoded[row, column])
        for channel in 1:3
            value = Float32(channels[channel])
            isfinite(value) && 0.0f0 <= value <= 1.0f0 || throw(ArgumentError(
                "decoded image channels must be finite values in [0, 1]",
            ))
            output[row, column, channel] = UInt8(clamp(
                round(Int, 255.0f0 * value, RoundNearest),
                0,
                255,
            ))
        end
    end
    return output
end

@inline function _qwen3_vl_tv_aa_cubic(value::Float64)
    distance = abs(value)
    if distance < 1.0
        return ((1.5 * distance - 2.5) * distance) * distance + 1.0
    elseif distance < 2.0
        return ((-0.5 * distance + 2.5) * distance - 4.0) * distance + 2.0
    end
    return 0.0
end

# Reproduce ATen 2.7.1's PIL-SIMD-derived antialiased uint8 interpolation
# table. Source indices remain zero-based until the scalar sampling loop.
function _qwen3_vl_tv_uint8_table(input_size::Int, output_size::Int)
    scale = Float64(input_size) / Float64(output_size)
    filter_scale = max(scale, 1.0)
    support = 2.0 * filter_scale
    inverse_filter_scale = inv(filter_scale)
    maximum_interpolation_size = 2 * ceil(Int, support) + 1
    float_rows = Vector{Tuple{Int,Vector{Float64}}}(undef, output_size)
    maximum_weight = 0.0

    for output_index in 0:(output_size - 1)
        center = scale * (Float64(output_index) + 0.5)
        first_source = max(trunc(Int, center - support + 0.5), 0)
        last_source = min(trunc(Int, center + support + 0.5), input_size)
        count = min(last_source - first_source, maximum_interpolation_size)
        weights = Vector{Float64}(undef, count)
        total = 0.0
        @inbounds for offset in 0:(count - 1)
            weight = _qwen3_vl_tv_aa_cubic(
                (Float64(first_source + offset) - center + 0.5) *
                inverse_filter_scale,
            )
            weights[offset + 1] = weight
            total += weight
        end
        @inbounds for index in eachindex(weights)
            weights[index] /= total
            maximum_weight = max(maximum_weight, weights[index])
        end
        float_rows[output_index + 1] = (first_source, weights)
    end

    precision = 0
    while precision < 22 && trunc(
        Int,
        maximum_weight * Float64(1 << (precision + 1)) + 0.5,
    ) <= typemax(Int16)
        precision += 1
    end
    multiplier = Float64(1 << precision)
    rows = Vector{Tuple{Int,Vector{Int16}}}(undef, output_size)
    for index in eachindex(float_rows)
        first_source, weights = float_rows[index]
        quantized = Vector{Int16}(undef, length(weights))
        @inbounds for weight_index in eachindex(weights)
            scaled = weights[weight_index] * multiplier
            quantized[weight_index] = Int16(trunc(
                Int,
                scaled + (scaled < 0.0 ? -0.5 : 0.5),
            ))
        end
        rows[index] = (first_source, quantized)
    end
    return rows, precision
end

# Each axis gets one quantized table and one destination per image size.
# Video requests can reuse both across every frame without sharing mutable
# scratch between requests.
function _qwen3_vl_resize_axis(height, width, channels, input_size, output_size)
    input_size == output_size && return nothing
    rows, precision = _qwen3_vl_tv_uint8_table(input_size, output_size)
    return (; rows, precision, output=Array{UInt8}(undef, height, width, channels))
end

function _qwen3_vl_resize_plan(input_size, output_height, output_width)
    h, w, c = input_size
    horizontal = _qwen3_vl_resize_axis(h, output_width, c, w, output_width)
    vertical = _qwen3_vl_resize_axis(output_height, output_width, c, h, output_height)
    return (; horizontal, vertical)
end

function _qwen3_vl_tv_uint8_axis!(image::AbstractArray{UInt8,3}, axis, dimension::Int)
    axis === nothing && return image
    (; rows, precision, output) = axis
    output_size = size(output, dimension)
    rounding_bias = Int64(1) << (precision - 1)
    input_height, input_width, channels = size(image)

    if dimension == 2
        @inbounds for channel in 1:channels, row in 1:input_height,
                      output_column in 1:output_size
            first_source, weights = rows[output_column]
            accumulator = rounding_bias
            for index in eachindex(weights)
                accumulator += Int64(weights[index]) *
                    Int64(image[row, first_source + index, channel])
            end
            output[row, output_column, channel] = UInt8(clamp(
                accumulator >> precision,
                0,
                255,
            ))
        end
        return output
    end

    @inbounds for channel in 1:channels, output_row in 1:output_size,
                  column in 1:input_width
        first_source, weights = rows[output_row]
        accumulator = rounding_bias
        for index in eachindex(weights)
            accumulator += Int64(weights[index]) *
                Int64(image[first_source + index, column, channel])
        end
        output[output_row, column, channel] = UInt8(clamp(
            accumulator >> precision,
            0,
            255,
        ))
    end
    return output
end

# Torchvision 0.22.1 performs a quantized UInt8 horizontal pass followed by a
# quantized UInt8 vertical pass. Keeping that order is required for exact fast
# image-processor parity.
function _qwen3_vl_resize_bicubic!(plan, image)
    horizontal = _qwen3_vl_tv_uint8_axis!(image, plan.horizontal, 2)
    return _qwen3_vl_tv_uint8_axis!(horizontal, plan.vertical, 1)
end

function _qwen3_vl_resize_bicubic(
    image::Array{UInt8,3},
    output_height::Int,
    output_width::Int,
)
    plan = _qwen3_vl_resize_plan(size(image), output_height, output_width)
    resized = _qwen3_vl_resize_bicubic!(plan, image)
    return resized === image ? copy(image) : resized
end

"""
    qwen3_vl_process_image(image; layout=:hwc, spec=...)
    qwen3_vl_process_image(path; spec=...)

Decode (for the path method), convert to RGB, apply the Qwen3-VL fast
processor's fused `(pixel - 255mean) / (255std)` normalization, and patchify
a single static image. The returned `pixel_values` uses LifeAI's
`(1536, patches)` convention and `grid_thw` is a `3×1` host matrix.

Smart resize reproduces the quantized two-pass CPU uint8 bicubic path used by
the frozen Torch 2.7.1 / torchvision 0.22.1 reference processor.
"""
function qwen3_vl_process_image(
    image::AbstractArray{UInt8,3};
    layout::Symbol=:hwc,
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    @inbounds for channel in 1:3
        isfinite(spec.image_mean[channel]) || throw(ArgumentError(
            "Qwen3-VL image_mean entries must be finite",
        ))
        isfinite(spec.image_std[channel]) && spec.image_std[channel] > 0.0f0 ||
            throw(ArgumentError(
                "Qwen3-VL image_std entries must be finite and positive",
            ))
    end
    rgb = _qwen3_vl_rgb_hwc(image, layout)
    original_height, original_width, _ = size(rgb)
    resized_height, resized_width = qwen3_vl_smart_resize(
        original_height,
        original_width;
        spec,
    )
    resized = _qwen3_vl_resize_bicubic(rgb, resized_height, resized_width)
    normalized = Array{Float32}(undef, 3, resized_height, resized_width)
    @inbounds for channel in 1:3
        # Transformers fast processing fuses rescale and normalize by scaling
        # mean/std to the uint8 domain before one Float32 normalization.
        mean_u8 = 255.0f0 * spec.image_mean[channel]
        std_u8 = 255.0f0 * spec.image_std[channel]
        for row in 1:resized_height, column in 1:resized_width
            normalized[channel, row, column] =
                (Float32(resized[row, column, channel]) - mean_u8) / std_u8
        end
    end
    grid = qwen3_vl_image_grid(original_height, original_width; spec)
    grid_thw = reshape(Int[grid...], 3, 1)
    pixels = qwen3_vl_patchify(normalized; spec)
    return Qwen3VLProcessedImage(
        pixels,
        grid_thw,
        (original_height, original_width),
        (resized_height, resized_width);
        spec,
    )
end

function qwen3_vl_process_image(
    path::AbstractString;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    return qwen3_vl_process_image(_qwen3_vl_decode_rgb(path); spec)
end

function _qwen3_vl_content_value(item, name::Symbol; default=nothing)
    return _hf_message_value(item, name; default)
end

function _qwen3_vl_content_has(item, name::Symbol)
    if item isa NamedTuple
        return hasproperty(item, name)
    elseif item isa AbstractDict
        return haskey(item, name) || haskey(item, String(name))
    end
    throw(ArgumentError(
        "Qwen3-VL content items must be NamedTuples or dictionaries",
    ))
end

function _qwen3_vl_content_list(raw, label::AbstractString)
    raw isa AbstractString && return nothing
    raw === nothing && return Any[]
    raw isa AbstractVector || raw isa Tuple || throw(ArgumentError(
        "$label content must be a string or a list of content objects",
    ))
    return collect(Any, raw)
end

function _qwen3_vl_render_content!(
    output::IO,
    raw_content,
    image_count::Base.RefValue{Int},
    video_count::Base.RefValue{Int};
    add_vision_id::Bool,
    assistant::Bool=false,
    system::Bool=false,
)
    if raw_content isa AbstractString
        print(output, raw_content)
        return
    end
    items = _qwen3_vl_content_list(raw_content, "Qwen3-VL chat")
    for item in items
        text = _qwen3_vl_content_value(item, :text; default=nothing)
        has_text = _qwen3_vl_content_has(item, :text)
        if assistant || system
            has_text || continue
            text isa AbstractString || throw(ArgumentError(
                "Qwen3-VL text content must be a non-null string",
            ))
            print(output, text)
            continue
        end
        content_type = _qwen3_vl_content_value(item, :type; default=nothing)
        has_image = content_type == "image" ||
            _qwen3_vl_content_has(item, :image) ||
            _qwen3_vl_content_has(item, :image_url)
        has_video = content_type == "video" ||
            _qwen3_vl_content_has(item, :video)
        if has_image
            image_count[] += 1
            add_vision_id && print(output, "Picture ", image_count[], ": ")
            print(output, "<|vision_start|><|image_pad|><|vision_end|>")
        elseif has_video
            video_count[] += 1
            add_vision_id && print(output, "Video ", video_count[], ": ")
            print(output, "<|vision_start|><|video_pad|><|vision_end|>")
        elseif has_text
            text isa AbstractString || throw(ArgumentError(
                "Qwen3-VL text content must be a non-null string",
            ))
            print(output, text)
        end
    end
end

function _qwen3_vl_content_truthy(raw_content)
    raw_content === nothing && return false
    raw_content isa AbstractString && return !isempty(raw_content)
    return !isempty(raw_content)
end

"""
    apply_qwen3_vl_chat_template(messages; tools=nothing,
                                 add_generation_prompt=true,
                                 add_vision_id=false)
    apply_qwen3_vl_chat_template(tokenizer, messages; kwargs...)

Render the frozen Qwen3-VL content-list chat template byte-for-byte. Image
items initially emit one image placeholder; expand it after image geometry is
known with [`qwen3_vl_expand_image_placeholders`](@ref). The tokenizer overload
additionally verifies the frozen tokenizer profile and chat-template identity.
"""
function _qwen3_vl_render_chat_template(
    messages;
    tools=nothing,
    add_generation_prompt::Bool=true,
    add_vision_id::Bool=false,
)
    message_list = collect(Any, messages)
    isempty(message_list) && throw(ArgumentError("chat messages must not be empty"))
    roles = String[]
    for message in message_list
        role = _hf_message_value(message, :role; required=true)
        role isa AbstractString || throw(ArgumentError("chat role must be a string"))
        String(role) in ("system", "user", "assistant", "tool") ||
            throw(ArgumentError("unsupported Qwen3-VL chat role $(repr(role))"))
        push!(roles, String(role))
    end
    (tools isa NamedTuple || tools isa AbstractDict) && throw(ArgumentError(
        "tools must be a list of tool declarations; wrap one tool in a vector",
    ))
    tool_list = tools === nothing ? Any[] : collect(Any, tools)
    output = IOBuffer()
    leading_system = roles[1] == "system"
    if !isempty(tool_list)
        print(output, "<|im_start|>system\n")
        if leading_system
            raw = _hf_message_value(message_list[1], :content; default=nothing)
            _qwen3_vl_render_content!(
                output, raw, Ref(0), Ref(0);
                add_vision_id, system=true,
            )
            print(output, "\n\n")
        end
        print(output, _QWEN3_TOOL_HEADER)
        for tool in tool_list
            print(output, "\n")
            _python_json(output, tool)
        end
        print(output, _QWEN3_TOOL_FOOTER)
    elseif leading_system
        print(output, "<|im_start|>system\n")
        raw = _hf_message_value(message_list[1], :content; default=nothing)
        _qwen3_vl_render_content!(
            output, raw, Ref(0), Ref(0);
            add_vision_id, system=true,
        )
        print(output, "<|im_end|>\n")
    end

    image_count = Ref(0)
    video_count = Ref(0)
    for index in eachindex(message_list)
        message = message_list[index]
        role = roles[index]
        raw = _hf_message_value(message, :content; default=nothing)
        if role == "user"
            print(output, "<|im_start|>user\n")
            _qwen3_vl_render_content!(
                output, raw, image_count, video_count; add_vision_id,
            )
            print(output, "<|im_end|>\n")
        elseif role == "assistant"
            print(output, "<|im_start|>assistant\n")
            _qwen3_vl_render_content!(
                output, raw, image_count, video_count;
                add_vision_id, assistant=true,
            )
            raw_calls = _hf_message_value(message, :tool_calls; default=nothing)
            calls = raw_calls === nothing ? Any[] : collect(Any, raw_calls)
            for (position, call) in enumerate(calls)
                (position > 1 || _qwen3_vl_content_truthy(raw)) && print(output, "\n")
                name, arguments = _qwen3_tool_call_fields(call)
                print(output, "<tool_call>\n{\"name\": \"", name, "\", \"arguments\": ")
                _python_json(output, _qwen3_tool_call_arguments(arguments))
                print(output, "}\n</tool_call>")
            end
            print(output, "<|im_end|>\n")
        elseif role == "tool"
            (index == 1 || roles[index - 1] != "tool") &&
                print(output, "<|im_start|>user")
            print(output, "\n<tool_response>\n")
            _qwen3_vl_render_content!(
                output, raw, image_count, video_count; add_vision_id,
            )
            print(output, "\n</tool_response>")
            (index == lastindex(message_list) || roles[index + 1] != "tool") &&
                print(output, "<|im_end|>\n")
        end
    end
    add_generation_prompt && print(output, "<|im_start|>assistant\n")
    return String(take!(output))
end

apply_qwen3_vl_chat_template(messages; kwargs...) =
    _qwen3_vl_render_chat_template(messages; kwargs...)

function apply_qwen3_vl_chat_template(
    tokenizer::HFQwen3Tokenizer,
    messages;
    kwargs...,
)
    tokenizer.profile === :qwen3_vl_generation || throw(ArgumentError(
        "Qwen3-VL chat rendering requires a Qwen3-VL tokenizer",
    ))
    _sha256_hex(tokenizer.chat_template) == _QWEN3_VL_CHAT_TEMPLATE_SHA256 ||
        throw(ArgumentError("Qwen3-VL chat template revision is not frozen"))
    return _qwen3_vl_render_chat_template(messages; kwargs...)
end

function _qwen3_vl_grid_columns(grids)
    grids === nothing && return NTuple{3,Int}[]
    if grids isa AbstractMatrix
        size(grids, 1) == 3 || throw(DimensionMismatch(
            "Qwen3-VL image grids must have shape (3, image_count)",
        ))
        return [
            _qwen3_vl_image_grid_tuple(collect(grids[:, index])) for
            index in axes(grids, 2)
        ]
    end
    if (grids isa Tuple || grids isa AbstractVector) && !isempty(grids)
        nested = any(
            value -> value isa Tuple || value isa AbstractVector,
            grids,
        )
        nested || return [_qwen3_vl_image_grid_tuple(grids)]
    end
    grids isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "Qwen3-VL image grids must be a matrix, one grid, or a grid collection",
    ))
    return [_qwen3_vl_image_grid_tuple(grid) for grid in grids]
end

"""Expand each image placeholder exactly once using its corresponding grid."""
function qwen3_vl_expand_image_placeholders(
    text::AbstractString,
    grids;
    spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
)
    image_token = "<|image_pad|>"
    pieces = split(String(text), image_token; keepempty=true)
    grid_values = _qwen3_vl_grid_columns(grids)
    length(pieces) == length(grid_values) + 1 || throw(ArgumentError(
        "Qwen3-VL image placeholder count $(length(pieces) - 1) does not " *
        "match image grid count $(length(grid_values))",
    ))
    output = IOBuffer()
    for index in eachindex(grid_values)
        print(output, pieces[index])
        print(output, repeat(
            image_token,
            qwen3_vl_image_token_count(grid_values[index]; spec),
        ))
    end
    print(output, pieces[end])
    return String(take!(output))
end

function _validate_qwen3_vl_rope_visual_mask_structure(visual_mask)
    visual_mask isa AbstractArray || throw(ArgumentError(
        "Qwen3-VL visual_mask must be an array",
    ))
    ndims(visual_mask) == 2 || throw(DimensionMismatch(
        "Qwen3-VL visual_mask must have shape (sequence, batch)",
    ))
    axes(visual_mask, 1) == Base.OneTo(size(visual_mask, 1)) &&
        axes(visual_mask, 2) == Base.OneTo(size(visual_mask, 2)) ||
        throw(ArgumentError(
            "Qwen3-VL visual_mask must use one-based axes",
        ))
    size(visual_mask, 1) > 0 || throw(ArgumentError(
        "Qwen3-VL prompt sequence length must be positive",
    ))
    size(visual_mask, 2) > 0 || throw(ArgumentError(
        "Qwen3-VL prompt batch size must be positive",
    ))
    eltype(visual_mask) <: Bool || throw(ArgumentError(
        "Qwen3-VL visual_mask must contain Bool values",
    ))
    return nothing
end

"""LifeAI-layout multimodal position ids, decode delta, and prompt masks."""
struct Qwen3VLRopeLayout{P,D,M,A}
    position_ids::P
    rope_deltas::D
    visual_mask::M
    attention_mask::A

    function Qwen3VLRopeLayout(
        position_ids,
        rope_deltas,
        visual_mask,
        attention_mask,
    )
        position_ids isa AbstractArray || throw(ArgumentError(
            "Qwen3-VL position_ids must be an array",
        ))
        ndims(position_ids) == 3 && size(position_ids, 1) == 3 ||
            throw(DimensionMismatch(
                "Qwen3-VL position_ids must have shape (3, sequence, batch)",
            ))
        axes(position_ids, 1) == Base.OneTo(size(position_ids, 1)) &&
            axes(position_ids, 2) == Base.OneTo(size(position_ids, 2)) &&
            axes(position_ids, 3) == Base.OneTo(size(position_ids, 3)) ||
            throw(ArgumentError(
                "Qwen3-VL position_ids must use one-based axes",
            ))
        eltype(position_ids) <: Integer && !(eltype(position_ids) <: Bool) ||
            throw(ArgumentError(
                "Qwen3-VL position_ids must be an integer array",
            ))

        rope_deltas isa AbstractArray || throw(ArgumentError(
            "Qwen3-VL rope_deltas must be an array",
        ))
        ndims(rope_deltas) == 2 || throw(DimensionMismatch(
            "Qwen3-VL rope_deltas must have shape (batch, 1)",
        ))
        axes(rope_deltas, 1) == Base.OneTo(size(rope_deltas, 1)) &&
            axes(rope_deltas, 2) == Base.OneTo(size(rope_deltas, 2)) ||
            throw(ArgumentError(
                "Qwen3-VL rope_deltas must use one-based axes",
            ))
        eltype(rope_deltas) <: Integer && !(eltype(rope_deltas) <: Bool) ||
            throw(ArgumentError(
                "Qwen3-VL rope_delta must be an integer array",
            ))

        _validate_qwen3_vl_rope_visual_mask_structure(visual_mask)

        attention_mask isa AbstractArray || throw(ArgumentError(
            "Qwen3-VL attention_mask must be an array",
        ))
        ndims(attention_mask) == 2 || throw(DimensionMismatch(
            "Qwen3-VL attention_mask must have shape (sequence, batch)",
        ))
        axes(attention_mask, 1) == Base.OneTo(size(attention_mask, 1)) &&
            axes(attention_mask, 2) == Base.OneTo(size(attention_mask, 2)) ||
            throw(ArgumentError(
                "Qwen3-VL attention_mask must use one-based axes",
            ))
        eltype(attention_mask) <: Bool || throw(ArgumentError(
            "Qwen3-VL attention_mask must contain Bool values",
        ))

        sequence_length, batch_size = size(visual_mask)
        size(position_ids) == (3, sequence_length, batch_size) ||
            throw(DimensionMismatch(
                "Qwen3-VL position_ids must match the prompt masks",
            ))
        size(rope_deltas) == (batch_size, 1) || throw(DimensionMismatch(
            "Qwen3-VL rope_deltas must have shape (batch, 1)",
        ))
        size(attention_mask) == (sequence_length, batch_size) ||
            throw(DimensionMismatch(
                "Qwen3-VL attention_mask must match visual_mask",
            ))

        return new{
            typeof(position_ids),
            typeof(rope_deltas),
            typeof(visual_mask),
            typeof(attention_mask),
        }(
            position_ids,
            rope_deltas,
            visual_mask,
            attention_mask,
        )
    end
end

function Qwen3VLRopeLayout(position_ids, rope_deltas, visual_mask)
    _validate_qwen3_vl_rope_visual_mask_structure(visual_mask)
    return Qwen3VLRopeLayout(
        position_ids,
        rope_deltas,
        visual_mask,
        trues(size(visual_mask)),
    )
end

function _qwen3_vl_token_matrix(input_ids)
    is_vector = input_ids isa AbstractVector
    (is_vector || input_ids isa AbstractMatrix) || throw(ArgumentError(
        "Qwen3-VL input_ids must be a vector or (sequence, batch) matrix",
    ))
    tokens = _strict_preserving_int_array(input_ids, "Qwen3-VL input_ids")
    return is_vector ? reshape(tokens, :, 1) : tokens
end

function _qwen3_vl_attention_matrix(attention_mask, dimensions)
    attention_mask === nothing && return trues(dimensions)
    normalized = attention_mask isa AbstractVector ?
        reshape(attention_mask, :, 1) : attention_mask
    normalized isa AbstractMatrix || throw(ArgumentError(
        "Qwen3-VL attention_mask must be a vector or matrix",
    ))
    size(normalized) == dimensions || throw(DimensionMismatch(
        "Qwen3-VL attention_mask must match input_ids",
    ))
    all(
        value -> value isa Bool ||
            (value isa Integer && (value == 0 || value == 1)),
        normalized,
    ) || throw(ArgumentError(
        "Qwen3-VL attention_mask values must be Bool or integer zero/one",
    ))
    return Bool.(normalized)
end

function _qwen3_vl_append_text_positions!(
    columns::Vector{NTuple{3,Int}},
    length::Int,
    start::Int,
)
    for offset in 0:(length - 1)
        value = start + offset
        push!(columns, (value, value, value))
    end
    return columns
end

function _qwen3_vl_visual_span(
    grid_t::Int,
    merged_h::Int,
    merged_w::Int,
    image_start::Int,
    prompt_length::Int,
)
    grid_t > 0 && merged_h > 0 && merged_w > 0 || throw(ArgumentError(
        "Qwen3-VL image grid dimensions must be positive",
    ))
    1 <= image_start <= prompt_length || throw(ArgumentError(
        "Qwen3-VL image placeholder start is outside the prompt",
    ))
    visual_exact = BigInt(grid_t) * BigInt(merged_h) * BigInt(merged_w)
    available = prompt_length - image_start + 1
    visual_exact <= available || throw(ArgumentError(
        "Qwen3-VL image placeholder run exceeds the prompt",
    ))
    visual_length = Int(visual_exact)
    last_visual = (image_start - 1) + visual_length
    return (; visual_length, last_visual)
end

"""
    qwen3_vl_rope_layout(input_ids, image_grid_thw; attention_mask=nothing)

Construct official Qwen3-VL temporal/height/width position ids for public
one-based LifeAI token ids. Output axes are `(3, sequence, 1)`; values remain
zero-based because they are RoPE coordinates, not token ids. Multiple images
in the single prompt are supported, while batches and video are deliberately
rejected in the Chapter 44 prefill boundary.
"""
function _qwen3_vl_checkpoint_token_id(
    raw_id::Int,
    vocab_size::Int,
    label::AbstractString,
)
    0 <= raw_id < vocab_size || throw(ArgumentError(
        "Qwen3-VL checkpoint $label must be in 0:$(vocab_size - 1)",
    ))
    return raw_id + 1
end

function qwen3_vl_rope_layout(
    input_ids,
    image_grid_thw=nothing;
    video_grid_thw=nothing,
    attention_mask=nothing,
    checkpoint::Qwen3VLCheckpointSpec=qwen3_vl_checkpoint_spec(),
)
    checkpoint_vocab_size = checkpoint.text.vocab_size
    image_token = _qwen3_vl_checkpoint_token_id(
        checkpoint.image_token_id,
        checkpoint_vocab_size,
        "image_token_id",
    )
    video_token = _qwen3_vl_checkpoint_token_id(
        checkpoint.video_token_id,
        checkpoint_vocab_size,
        "video_token_id",
    )
    vision_start = _qwen3_vl_checkpoint_token_id(
        checkpoint.vision_start_token_id,
        checkpoint_vocab_size,
        "vision_start_token_id",
    )
    vision_end = _qwen3_vl_checkpoint_token_id(
        checkpoint.vision_end_token_id,
        checkpoint_vocab_size,
        "vision_end_token_id",
    )
    tokens = _qwen3_vl_token_matrix(input_ids)
    sequence_length, batch_size = size(tokens)
    batch_size == 1 || throw(ArgumentError(
        "Chapter 44 Qwen3-VL mRoPE supports batch size one",
    ))
    sequence_length > 0 || throw(ArgumentError(
        "Qwen3-VL input_ids must contain at least one token",
    ))
    sequence_length <= checkpoint.text.max_position_embeddings ||
        throw(ArgumentError(
            "Qwen3-VL input length $sequence_length exceeds checkpoint " *
            "context $(checkpoint.text.max_position_embeddings)",
        ))
    all(id -> 1 <= id <= checkpoint_vocab_size, tokens) ||
        throw(ArgumentError("Qwen3-VL input_ids contain an out-of-vocabulary id"))
    mask = _qwen3_vl_attention_matrix(attention_mask, size(tokens))
    all(any(view(mask, :, batch)) for batch in 1:batch_size) ||
        throw(ArgumentError("every Qwen3-VL batch item must contain a valid token"))

    grids = image_grid_thw === nothing ? NTuple{3,Int}[] :
        _qwen3_vl_grid_columns(image_grid_thw)
    # Qwen3-VL represents video timestamps as text between per-temporal-group
    # <|vision_start|><|video_pad|>...<|vision_end|> blocks, so each (t, h, w)
    # video grid is split into `t` temporal blocks of (1, h, w), matching
    # Transformers' `get_rope_index`.
    raw_video_grids = video_grid_thw === nothing ? NTuple{3,Int}[] :
        _qwen3_vl_grid_columns(video_grid_thw)
    split_video_grids = NTuple{3,Int}[]
    for (grid_t, grid_h, grid_w) in raw_video_grids
        for _ in 1:grid_t
            push!(split_video_grids, (1, grid_h, grid_w))
        end
    end

    position_ids = ones(Int, 3, sequence_length, batch_size)
    visual_mask = falses(sequence_length, batch_size)
    deltas = Matrix{Int}(undef, batch_size, 1)
    merge_size = checkpoint.vision.spatial_merge_size
    image_grid_index = 0
    video_grid_index = 0

    for batch in 1:batch_size
        valid_positions = findall(view(mask, :, batch))
        filtered = tokens[valid_positions, batch]
        if video_grid_thw === nothing && (video_token in filtered)
            throw(ArgumentError(
                "Qwen3-VL video mRoPE requires the timestamp video processor",
            ))
        end
        media_starts = Tuple{Symbol,Int}[]
        for index in eachindex(filtered)
            filtered[index] == vision_start || continue
            index < length(filtered) || throw(ArgumentError(
                "Qwen3-VL vision_start token cannot terminate the prompt",
            ))
            next_tok = filtered[index + 1]
            if next_tok == image_token
                push!(media_starts, (:image, index + 1))
            elseif next_tok == video_token
                push!(media_starts, (:video, index + 1))
            end
        end

        if isempty(media_starts)
            isempty(grids) || throw(ArgumentError(
                "Qwen3-VL image grids were provided without image placeholders",
            ))
            isempty(split_video_grids) || throw(ArgumentError(
                "Qwen3-VL video grids were provided without video placeholders",
            ))
            image_token in filtered && throw(ArgumentError(
                "Qwen3-VL image placeholder is not preceded by vision_start",
            ))
            video_token in filtered && throw(ArgumentError(
                "Qwen3-VL video placeholder is not preceded by vision_start",
            ))
            for (offset, source_position) in enumerate(valid_positions)
                value = offset - 1
                position_ids[:, source_position, batch] .= value
            end
            # Padding positions retain the HF sentinel value `1`, so taking a
            # maximum over the full storage is wrong for a single valid token.
            # Valid text coordinates are exactly 0:(nvalid - 1).
            deltas[batch, 1] = length(valid_positions) - sequence_length
            continue
        end

        columns = NTuple{3,Int}[]
        sizehint!(columns, length(filtered))
        cursor = 1
        next_base = 0
        for (media_kind, media_start) in media_starts
            expected_token = media_kind === :image ? image_token : video_token
            grid_t, grid_h, grid_w = if media_kind === :image
                image_grid_index += 1
                image_grid_index <= length(grids) || throw(ArgumentError(
                    "Qwen3-VL prompt contains more image placeholders than grids",
                ))
                gt, gh, gw = grids[image_grid_index]
                gt == 1 || throw(ArgumentError(
                    "Qwen3-VL image grids must have grid_t == 1",
                ))
                (gt, gh, gw)
            else
                video_grid_index += 1
                video_grid_index <= length(split_video_grids) || throw(ArgumentError(
                    "Qwen3-VL prompt contains more video placeholders than video grids",
                ))
                split_video_grids[video_grid_index]
            end
            (grid_h % merge_size == 0 && grid_w % merge_size == 0) ||
                throw(ArgumentError(
                    "Qwen3-VL $(media_kind) grid is not divisible by spatial merge size",
                ))
            merged_h = grid_h ÷ merge_size
            merged_w = grid_w ÷ merge_size
            media_start >= cursor || throw(ArgumentError(
                "Qwen3-VL $(media_kind) placeholders overlap",
            ))
            span = _qwen3_vl_visual_span(
                grid_t,
                merged_h,
                merged_w,
                media_start,
                length(filtered),
            )
            last_visual = span.last_visual
            all(==(expected_token), view(filtered, media_start:last_visual)) ||
                throw(ArgumentError(
                    "Qwen3-VL $(media_kind) placeholder run is not contiguous or " *
                    "has the wrong length",
                ))
            last_visual < length(filtered) || throw(ArgumentError(
                "Qwen3-VL $(media_kind) placeholder run must be followed by vision_end",
            ))
            filtered[last_visual + 1] == vision_end || throw(ArgumentError(
                "Qwen3-VL $(media_kind) placeholder run must be followed by vision_end",
            ))

            text_length = media_start - cursor
            _qwen3_vl_append_text_positions!(
                columns,
                text_length,
                next_base,
            )
            visual_base = next_base + text_length
            for temporal in 0:(grid_t - 1), height in 0:(merged_h - 1),
                width in 0:(merged_w - 1)
                push!(columns, (
                    visual_base + temporal,
                    visual_base + height,
                    visual_base + width,
                ))
            end
            next_base = visual_base + max(grid_t, merged_h, merged_w)
            for filtered_index in media_start:last_visual
                visual_mask[valid_positions[filtered_index], batch] = true
            end
            cursor = last_visual + 1
        end
        if cursor <= length(filtered)
            tail_length = length(filtered) - cursor + 1
            _qwen3_vl_append_text_positions!(
                columns,
                tail_length,
                next_base,
            )
            next_base += tail_length
        end
        length(columns) == length(filtered) || error(
            "internal Qwen3-VL mRoPE position length mismatch",
        )
        total_visual_tokens = count(t -> t == image_token || t == video_token, filtered)
        total_visual_tokens == count(view(visual_mask, :, batch)) ||
            throw(ArgumentError(
                "Qwen3-VL prompt contains an orphan or extra visual placeholder",
            ))
        for (index, source_position) in enumerate(valid_positions)
            position_ids[:, source_position, batch] .= columns[index]
        end
        deltas[batch, 1] = next_base - sequence_length
    end
    image_grid_index == length(grids) || throw(ArgumentError(
        "Qwen3-VL image grid count exceeds prompt image placeholders",
    ))
    video_grid_index == length(split_video_grids) || throw(ArgumentError(
        "Qwen3-VL video grid count exceeds prompt video placeholders",
    ))
    return Qwen3VLRopeLayout(position_ids, deltas, visual_mask, mask)
end

# ---------------------------------------------------------------------------
# Chapter 151: Qwen3-VL video preprocessing, patchify, and timestamp expansion
# ---------------------------------------------------------------------------

"""
    load_hf_qwen3_vl_video_processor_config(path, vision_spec)

Strictly parse `video_preprocessor_config.json`, verify its frozen SHA-256 and
supported fields, and require its patch geometry to match `Qwen3VLVisionSpec`.
"""
function load_hf_qwen3_vl_video_processor_config(
    path::AbstractString,
    vision_spec::Qwen3VLVisionSpec=qwen3_vl_checkpoint_spec().vision,
)
    config = _json_object(path)
    _qwen3_vl_exact_json_keys(
        config,
        (
            "size",
            "patch_size",
            "temporal_patch_size",
            "merge_size",
            "image_mean",
            "image_std",
            "processor_class",
            "video_processor_type",
        ),
        path,
        "video preprocessor config",
    )
    size_config = _json_required(config, "size", path)
    _qwen3_vl_exact_json_keys(
        size_config,
        ("shortest_edge", "longest_edge"),
        path,
        "size",
    )
    parsed = Qwen3VLProcessorSpec(
        qwen3_vl_video_processor_spec().preprocessor_config_sha256,
        _qwen3_vl_processor_string(
            _json_required(config, "processor_class", path),
            "processor_class",
            path,
        ),
        _qwen3_vl_processor_string(
            _json_required(config, "video_processor_type", path),
            "video_processor_type",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(size_config, "shortest_edge", path),
            "size.shortest_edge",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(size_config, "longest_edge", path),
            "size.longest_edge",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "patch_size", path),
            "patch_size",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "temporal_patch_size", path),
            "temporal_patch_size",
            path,
        ),
        _qwen3_vl_processor_int(
            _json_required(config, "merge_size", path),
            "merge_size",
            path,
        ),
        _qwen3_vl_processor_triplet(
            _json_required(config, "image_mean", path),
            "image_mean",
            path,
        ),
        _qwen3_vl_processor_triplet(
            _json_required(config, "image_std", path),
            "image_std",
            path,
        ),
    )
    frozen = qwen3_vl_video_processor_spec()
    parsed.processor_class == frozen.processor_class || throw(ArgumentError(
        "unsupported Qwen3-VL video processor_class $(repr(parsed.processor_class))",
    ))
    parsed.image_processor_type == frozen.image_processor_type || throw(ArgumentError(
        "unsupported Qwen3-VL video_processor_type $(repr(parsed.image_processor_type))",
    ))
    parsed.min_pixels == frozen.min_pixels &&
        parsed.max_pixels == frozen.max_pixels &&
        parsed.patch_size == frozen.patch_size &&
        parsed.temporal_patch_size == frozen.temporal_patch_size &&
        parsed.merge_size == frozen.merge_size &&
        parsed.image_mean == frozen.image_mean &&
        parsed.image_std == frozen.image_std || throw(ArgumentError(
            "Qwen3-VL video preprocessor parameters do not match the frozen spec",
        ))
    _qwen3_vl_processor_matches_vision(parsed, vision_spec) || throw(ArgumentError(
        "Qwen3-VL video processor patch geometry does not match the vision architecture",
    ))
    actual_sha256 = _qwen3_vl_processor_sha256_file(path)
    actual_sha256 == frozen.preprocessor_config_sha256 || throw(ArgumentError(
        "Qwen3-VL video preprocessor config checksum mismatch: expected " *
        "$(frozen.preprocessor_config_sha256), computed $actual_sha256",
    ))
    return frozen
end

"""
    qwen3_vl_video_smart_resize(num_frames, height, width;
                                spec=qwen3_vl_video_processor_spec())

Official Transformers `video_processing_qwen3_vl.smart_resize` policy.
"""
function qwen3_vl_video_smart_resize(
    num_frames,
    height,
    width;
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
    temporal_factor=nothing,
    factor=nothing,
    min_pixels=nothing,
    max_pixels=nothing,
)
    t_int = _qwen3_vl_positive_host_int(num_frames, "num_frames")
    height_int = _qwen3_vl_positive_host_int(height, "height")
    width_int = _qwen3_vl_positive_host_int(width, "width")
    tf_int = _qwen3_vl_positive_host_int(
        temporal_factor === nothing ? spec.temporal_patch_size : temporal_factor,
        "temporal_factor",
    )
    factor_int = _qwen3_vl_positive_host_int(
        factor === nothing ?
            _qwen3_vl_checked_mul(spec.patch_size, spec.merge_size, "video resize factor") :
            factor,
        "factor",
    )
    min_pixels_int = _qwen3_vl_positive_host_int(
        min_pixels === nothing ? spec.min_pixels : min_pixels,
        "min_pixels",
    )
    max_pixels_int = _qwen3_vl_positive_host_int(
        max_pixels === nothing ? spec.max_pixels : max_pixels,
        "max_pixels",
    )
    min_pixels_int <= max_pixels_int || throw(ArgumentError(
        "video min_pixels must not exceed max_pixels",
    ))
    t_int >= tf_int || throw(ArgumentError(
        "video num_frames ($t_int) must be at least temporal_factor ($tf_int)",
    ))
    (height_int >= factor_int && width_int >= factor_int) || throw(ArgumentError(
        "video frame dimensions ($height_int, $width_int) must be at least factor ($factor_int)",
    ))
    longer = max(height_int, width_int)
    shorter = min(height_int, width_int)
    widemul(shorter, 200) >= longer || throw(ArgumentError(
        "video frame aspect ratio must not exceed 200",
    ))

    wide_type = widen(Int)
    h_bar = round(wide_type, Float64(height_int) / Float64(factor_int), RoundNearest) * factor_int
    w_bar = round(wide_type, Float64(width_int) / Float64(factor_int), RoundNearest) * factor_int
    t_bar = round(wide_type, Float64(t_int) / Float64(tf_int), RoundNearest) * tf_int

    volume = t_bar * h_bar * w_bar
    original_volume = Float64(widemul(widemul(t_int, height_int), width_int))
    if volume > max_pixels_int
        beta = sqrt(original_volume / Float64(max_pixels_int))
        hq = floor(Int, Float64(height_int) / beta / Float64(factor_int))
        wq = floor(Int, Float64(width_int) / beta / Float64(factor_int))
        resized_height = max(factor_int, _qwen3_vl_checked_mul(hq, factor_int, "resized height"))
        resized_width = max(factor_int, _qwen3_vl_checked_mul(wq, factor_int, "resized width"))
    elseif volume < min_pixels_int
        beta = sqrt(Float64(min_pixels_int) / original_volume)
        hq = ceil(Int, Float64(height_int) * beta / Float64(factor_int))
        wq = ceil(Int, Float64(width_int) * beta / Float64(factor_int))
        resized_height = _qwen3_vl_checked_mul(hq, factor_int, "resized height")
        resized_width = _qwen3_vl_checked_mul(wq, factor_int, "resized width")
    else
        resized_height = Int(h_bar)
        resized_width = Int(w_bar)
    end
    return resized_height, resized_width
end

"""Return `(grid_t, grid_h, grid_w)` for a video with `num_frames` frames."""
function qwen3_vl_video_grid(
    num_frames,
    height,
    width;
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    t_int = _qwen3_vl_positive_host_int(num_frames, "num_frames")
    resized_h, resized_w = qwen3_vl_video_smart_resize(t_int, height, width; spec)
    tp = spec.temporal_patch_size
    grid_t = cld(t_int, tp)
    grid_h = resized_h ÷ spec.patch_size
    grid_w = resized_w ÷ spec.patch_size
    return (grid_t, grid_h, grid_w)
end

"""Return merged visual token count `grid_t * (grid_h ÷ merge) * (grid_w ÷ merge)`."""
function qwen3_vl_video_token_count(
    grid;
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    grid_t, grid_h, grid_w = _qwen3_vl_image_grid_tuple(grid)
    (grid_h % spec.merge_size == 0 && grid_w % spec.merge_size == 0) ||
        throw(ArgumentError("video grid height and width must be divisible by merge_size"))
    per_frame = _qwen3_vl_checked_mul(
        grid_h ÷ spec.merge_size,
        grid_w ÷ spec.merge_size,
        "video per-frame token count",
    )
    return _qwen3_vl_checked_mul(grid_t, per_frame, "video total token count")
end

"""
    qwen3_vl_video_timestamps(frame_indices, fps; merge_size=2)

Compute per-temporal-group midpoint timestamps matching
`Qwen3VLProcessor._calculate_timestamps`.
"""
function qwen3_vl_video_timestamps(
    frame_indices,
    fps::Real;
    merge_size::Integer=2,
)
    fps isa Bool && throw(ArgumentError("video fps must be a positive real number"))
    fps_f64 = Float64(fps)
    isfinite(fps_f64) && fps_f64 > 0.0 || throw(ArgumentError(
        "video fps must be finite and positive",
    ))
    ms = _qwen3_vl_positive_host_int(merge_size, "merge_size")
    indices = _strict_host_int_array(collect(frame_indices), "video frame_indices")
    !isempty(indices) || throw(ArgumentError("video frame_indices must not be empty"))
    all(i -> i >= 0, indices) || throw(ArgumentError(
        "video frame_indices must be non-negative",
    ))
    # Padding repeats the final source frame. Only the endpoints of each
    # group enter the midpoint, so even a large merge size needs no padding.
    return Float64[
        (Float64(indices[i]) / fps_f64 +
         Float64(indices[i + min(ms - 1, length(indices) - i)]) / fps_f64) / 2.0
        for i in 1:ms:length(indices)
    ]
end

function _qwen3_vl_format_timestamp_1dp(value::Float64)
    tenths = round(Int64, value * 10.0, RoundNearest)
    sign_prefix = tenths < 0 ? "-" : ""
    abs_tenths = abs(tenths)
    return string(sign_prefix, abs_tenths ÷ 10, '.', abs_tenths % 10)
end

"""
    qwen3_vl_patchify_video(frames; spec=qwen3_vl_video_processor_spec())

Patchify a sequence of normalized `C×H×W` Float32 frames into LifeAI layout
`(C * temporal_patch_size * patch_size^2, grid_t * grid_h * grid_w)`, matching
Transformers `Qwen3VLVideoProcessor._preprocess` exact merge-group and temporal
patch ordering.
"""
function qwen3_vl_patchify_video(
    frames::AbstractVector{<:AbstractArray{<:AbstractFloat,3}};
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    !isempty(frames) || throw(ArgumentError("Qwen3-VL video requires at least one frame"))
    length(frames) >= spec.temporal_patch_size || throw(ArgumentError(
        "Qwen3-VL video requires at least $(spec.temporal_patch_size) frames",
    ))
    ref_size = size(frames[1])
    channels, height, width = ref_size
    channels == length(spec.image_mean) || throw(ArgumentError(
        "Qwen3-VL video patchify expects $(length(spec.image_mean)) channels; got $channels",
    ))
    factor = _qwen3_vl_checked_mul(spec.patch_size, spec.merge_size, "video patch/merge factor")
    (height > 0 && width > 0 && height % factor == 0 && width % factor == 0) ||
        throw(ArgumentError(
            "video frame height and width must be positive multiples of $factor",
        ))
    elem_type = eltype(frames[1])
    for (idx, frame) in enumerate(frames)
        size(frame) == ref_size || throw(DimensionMismatch(
            "video frame $idx shape $(size(frame)) does not match frame 1 shape $ref_size",
        ))
        all(d -> axes(frame, d) == Base.OneTo(size(frame, d)), 1:3) ||
            throw(ArgumentError("video frame $idx must use one-based axes"))
        all(isfinite, frame) || throw(ArgumentError(
            "video frame $idx must contain only finite values",
        ))
    end

    flattened = _qwen3_vl_video_patch_matrix(elem_type, length(frames), height, width, spec)
    for (idx, frame) in enumerate(frames)
        _qwen3_vl_pack_video_frame!(flattened, frame, idx, length(frames), spec)
    end
    return flattened
end

function _qwen3_vl_video_patch_matrix(::Type{T}, nframes, height, width, spec) where {T}
    channels = length(spec.image_mean)
    tp = spec.temporal_patch_size
    grid_t = cld(nframes, tp)
    grid_h = height ÷ spec.patch_size
    grid_w = width ÷ spec.patch_size
    total_patches = _qwen3_vl_checked_mul(
        grid_t,
        _qwen3_vl_checked_mul(grid_h, grid_w, "video frame patch count"),
        "video total patch count",
    )
    feature_width = _qwen3_vl_checked_mul(
        channels,
        _qwen3_vl_checked_mul(
            tp,
            _qwen3_vl_checked_mul(spec.patch_size, spec.patch_size, "patch area"),
            "temporal patch area",
        ),
        "video patch feature width",
    )
    return Matrix{T}(undef, feature_width, total_patches)
end

# Write one frame's temporal slot directly. Both public paths share the
# merge-group ordering. UInt8 frames are HWC, normalized floats are CHW.
function _qwen3_vl_pack_video_frame!(
    pixels, frame::AbstractArray{T,3}, idx, nframes, spec,
) where {T}
    p, m, tp = spec.patch_size, spec.merge_size, spec.temporal_patch_size
    height, width = T === UInt8 ? (size(frame, 1), size(frame, 2)) :
                                  (size(frame, 2), size(frame, 3))
    grid_h, grid_w = height ÷ p, width ÷ p
    group, slot = divrem(idx - 1, tp)
    last_slot = idx == nframes ? tp - 1 : slot
    patch = group * grid_h * grid_w
    @inbounds for gh in 0:(grid_h ÷ m - 1), gw in 0:(grid_w ÷ m - 1),
                  mh in 0:(m - 1), mw in 0:(m - 1)
        patch += 1
        row = (gh * m + mh) * p
        col = (gw * m + mw) * p
        for c in 1:3, dt in slot:last_slot
            feature = ((c - 1) * tp + dt) * p * p
            mean_u8 = 255.0f0 * spec.image_mean[c]
            std_u8 = 255.0f0 * spec.image_std[c]
            for i in 1:p, j in 1:p
                feature += 1
                if T === UInt8
                    value = (Float32(frame[row + i, col + j, c]) - mean_u8) / std_u8
                    isfinite(value) || throw(ArgumentError(
                        "video frame $idx must contain only finite normalized values",
                    ))
                    pixels[feature, patch] = value
                else
                    pixels[feature, patch] = frame[c, row + i, col + j]
                end
            end
        end
    end
    return nothing
end

"""Validated output of processing one raw video frame sequence for Qwen3-VL."""
struct Qwen3VLProcessedVideo
    pixel_values::Matrix{Float32}
    grid_thw::Matrix{Int}
    original_size::Tuple{Int,Int}
    resized_size::Tuple{Int,Int}
    num_frames::Int
    fps::Float64
    frame_indices::Vector{Int}
    timestamps::Vector{Float64}
end

function _qwen3_vl_video_frame_to_hwc(frame, layout::Symbol)
    if frame isa AbstractString
        return _qwen3_vl_decode_rgb(frame)
    elseif frame isa AbstractArray{UInt8,3}
        resolved_layout = if layout === :auto
            size(frame, 3) == 3 ? :hwc :
            size(frame, 1) == 3 ? :chw :
            throw(DimensionMismatch("video UInt8 frame must have three RGB channels"))
        else
            layout
        end
        if frame isa StridedArray && all(d -> axes(frame, d) == Base.OneTo(size(frame, d)), 1:3)
            resolved_layout === :hwc && size(frame, 3) == 3 && return frame
            resolved_layout === :chw && size(frame, 1) == 3 &&
                return PermutedDimsArray(frame, (2, 3, 1))
        end
        return convert(Array{UInt8,3}, _qwen3_vl_rgb_hwc(frame, resolved_layout))
    end
    throw(ArgumentError(
        "video frame must be a local image path or a 3D UInt8 RGB array",
    ))
end

"""
    qwen3_vl_process_video(frames; fps=24.0, frame_indices=nothing,
                           target_fps=2.0, min_frames=4, max_frames=32,
                           frame_sampling=:uniform, layout=:auto, spec=qwen3_vl_video_processor_spec())

Use `frame_sampling=:adjacent_pairs` on a local container to group neighboring
source frames. Already sampled RGB inputs keep their own source indices.

Decode/normalize a local video container file path (MP4/MKV/WebM via ffmpeg),
a sequence of video frames (vector of paths or 3D UInt8 arrays), or a 4D UInt8
tensor `(T, H, W, 3)`, smart-resize with the frozen video policy, apply fused
uint8 bicubic normalization, patchify temporally, and compute official midpoint
timestamps.
"""
function qwen3_vl_process_video(
    frames;
    fps::Real=24.0,
    frame_indices=nothing,
    target_fps::Real=2.0,
    min_frames::Integer=4,
    max_frames::Integer=32,
    frame_sampling=:uniform,
    layout::Symbol=:auto,
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    sampling = _qwen3_vl_frame_sampling(frame_sampling)
    if sampling !== :uniform && (!(frames isa AbstractString) || frame_indices !== nothing)
        throw(ArgumentError("frame_sampling applies only to unsampled local video containers"))
    end
    if frames isa AbstractString
        decoded = qwen3_vl_decode_video_file(
            frames;
            target_fps,
            min_frames,
            max_frames,
            frame_sampling=sampling,
            frame_factor=spec.temporal_patch_size,
        )
        return qwen3_vl_process_video(
            decoded.frames;
            fps=decoded.source_fps,
            frame_indices=decoded.frame_indices,
            layout=:hwc,
            spec,
        )
    elseif frames isa Qwen3VLDecodedVideo
        return qwen3_vl_process_video(
            frames.frames;
            fps=frames.source_fps,
            frame_indices=frames.frame_indices,
            layout=:hwc,
            spec,
        )
    end
    raw_frames, frame_layout = if frames isa AbstractArray{UInt8,4}
        if layout === :thwc || (layout === :auto && size(frames, 4) == 3)
            eachslice(frames; dims=1), :hwc
        elseif layout === :hwct || (layout === :auto && size(frames, 3) == 3)
            eachslice(frames; dims=4), :hwc
        elseif layout === :tchw || (layout === :auto && size(frames, 2) == 3)
            eachslice(frames; dims=1), :chw
        else
            throw(DimensionMismatch("4D UInt8 video tensor must have 3 RGB channels"))
        end
    elseif frames isa AbstractVector || frames isa Tuple
        frames, layout
    else
        throw(ArgumentError(
            "Qwen3-VL video payload must be a vector/tuple of frames or a 4D UInt8 tensor",
        ))
    end
    num_frames = length(raw_frames)
    num_frames >= spec.temporal_patch_size || throw(ArgumentError(
        "Qwen3-VL video requires at least $(spec.temporal_patch_size) frames; got $num_frames",
    ))

    resolved_indices = frame_indices === nothing ? collect(0:(num_frames - 1)) :
        _strict_host_int_array(collect(frame_indices), "video frame_indices")
    length(resolved_indices) == num_frames || throw(DimensionMismatch(
        "video frame_indices length ($(length(resolved_indices))) must equal num_frames ($num_frames)",
    ))
    timestamps = qwen3_vl_video_timestamps(
        resolved_indices,
        fps;
        merge_size=spec.temporal_patch_size,
    )
    # Validate timing before any image I/O, and decode each frame only once.
    first_rgb = _qwen3_vl_video_frame_to_hwc(first(raw_frames), frame_layout)
    original_size = (size(first_rgb, 1), size(first_rgb, 2))
    resized_height, resized_width = qwen3_vl_video_smart_resize(num_frames, original_size...; spec)
    plan = _qwen3_vl_resize_plan(size(first_rgb), resized_height, resized_width)
    pixels = _qwen3_vl_video_patch_matrix(Float32, num_frames, resized_height, resized_width, spec)
    for idx in 1:num_frames
        hwc = idx == 1 ? first_rgb :
            _qwen3_vl_video_frame_to_hwc(raw_frames[begin + idx - 1], frame_layout)
        size(hwc) == size(first_rgb) || throw(DimensionMismatch(
            "video frame $idx size $(size(hwc)) does not match frame 1 size $(size(first_rgb))",
        ))
        resized = _qwen3_vl_resize_bicubic!(plan, hwc)
        _qwen3_vl_pack_video_frame!(pixels, resized, idx, num_frames, spec)
    end
    grid_thw = reshape(Int[cld(num_frames, spec.temporal_patch_size),
        resized_height ÷ spec.patch_size, resized_width ÷ spec.patch_size], 3, 1)
    length(timestamps) == grid_thw[1] || error(
        "internal Qwen3-VL video timestamp count mismatch",
    )
    return Qwen3VLProcessedVideo(
        pixels,
        grid_thw,
        original_size,
        (resized_height, resized_width),
        num_frames,
        Float64(fps),
        resolved_indices,
        timestamps,
    )
end

"""
    qwen3_vl_expand_video_placeholders(text, video_grids, timestamps_list;
                                       spec=qwen3_vl_video_processor_spec())

Expand each `<|vision_start|><|video_pad|><|vision_end|>` (or bare
`<|video_pad|>`) placeholder into official timestamped per-temporal-group runs:
`"<t.d seconds><|vision_start|><|video_pad|>...<|vision_end|>"`.
"""
function qwen3_vl_expand_video_placeholders(
    text::AbstractString,
    video_grids,
    timestamps_list;
    spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
)
    grid_values = _qwen3_vl_grid_columns(video_grids)
    ts_list = if !isempty(grid_values) && timestamps_list isa AbstractVector{<:Real}
        [Float64.(collect(timestamps_list))]
    else
        [Float64.(collect(ts)) for ts in timestamps_list]
    end
    length(ts_list) == length(grid_values) || throw(ArgumentError(
        "Qwen3-VL video timestamps count $(length(ts_list)) does not match video grid count $(length(grid_values))",
    ))
    vision_start = "<|vision_start|>"
    video_token = "<|video_pad|>"
    vision_end = "<|vision_end|>"
    wrapped = vision_start * video_token * vision_end
    placeholder_sentinel = "\0__LIFEAI_VIDEO_PAD__\0"

    rendered = String(text)
    count_found = 0
    for index in eachindex(grid_values)
        grid_t, grid_h, grid_w = grid_values[index]
        (grid_h % spec.merge_size == 0 && grid_w % spec.merge_size == 0) ||
            throw(ArgumentError("video grid height and width must be divisible by merge_size"))
        ts = ts_list[index]
        length(ts) == grid_t || throw(ArgumentError(
            "video $index timestamp length ($(length(ts))) must equal grid_t ($grid_t)",
        ))
        frame_seqlen = _qwen3_vl_checked_mul(
            grid_h ÷ spec.merge_size,
            grid_w ÷ spec.merge_size,
            "video frame token count",
        )
        io = IOBuffer()
        for frame_idx in 1:grid_t
            print(io, "<", _qwen3_vl_format_timestamp_1dp(ts[frame_idx]), " seconds>")
            print(io, vision_start, repeat(placeholder_sentinel, frame_seqlen), vision_end)
        end
        replacement = String(take!(io))
        if occursin(wrapped, rendered)
            rendered = replace(rendered, wrapped => replacement; count=1)
            count_found += 1
        elseif occursin(video_token, rendered)
            rendered = replace(rendered, video_token => replacement; count=1)
            count_found += 1
        else
            throw(ArgumentError(
                "Qwen3-VL video placeholder count $count_found does not match video grid count $(length(grid_values))",
            ))
        end
    end
    occursin(video_token, rendered) && throw(ArgumentError(
        "Qwen3-VL prompt contains more video placeholders than video grids",
    ))
    return replace(rendered, placeholder_sentinel => video_token)
end
