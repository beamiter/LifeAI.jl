"""
    Qwen3VLPreparedMedia(vision_parameters, item; processor_spec, video_processor_spec)

Process a single raw chat content item such as `(type="video", video=path)`
once. Pass the resulting object as the `video` or `image` value in later
single or batched chats. The question, decoder cache and sampling settings
can change. Sampling and timing options belong on the original video item.

This holds the vision parameters by reference and retains only the four
merged feature matrices and media metadata from the forward pass. Reuse it
with the same vision parameters and processor settings. Treat the features
and weights as read-only and prepare again after any in-place weight update.
"""
struct Qwen3VLPreparedMedia{V,F}
    vision::V
    processor::Qwen3VLProcessorSpec
    kind::Symbol
    grid::NTuple{3,Int}
    original_size::Tuple{Int,Int}
    resized_size::Tuple{Int,Int}
    timestamps::Tuple{Vararg{Float64}}
    features::F

    function Qwen3VLPreparedMedia(vision, item;
        processor_spec::Qwen3VLProcessorSpec=qwen3_vl_processor_spec(),
        video_processor_spec::Qwen3VLProcessorSpec=qwen3_vl_video_processor_spec(),
    )
        entry = only(_qwen3_vl_generation_media(((role="user", content=(item,)),)))
        entry.payload isa Qwen3VLPreparedMedia &&
            throw(ArgumentError("media has already been prepared"))
        kind = entry.kind
        spec = kind === :image ? processor_spec : video_processor_spec
        spec.patch_size == vision.spec.patch_size &&
            spec.temporal_patch_size == vision.spec.temporal_patch_size &&
            spec.merge_size == vision.spec.spatial_merge_size ||
            throw(DimensionMismatch("processor patch geometry does not match the vision tower"))
        processed = _qwen3_vl_process_media_item(entry, spec)
        grid = Tuple(processed.grid_thw)
        count = qwen3_vl_video_token_count(grid; spec)
        result = _qwen3_vl_generation_vision_features(vision, processed, 1)
        features = _qwen3_vl_merged_features(vision, result, count)
        timestamps = kind === :image ? () : Tuple(processed.timestamps)
        return new{typeof(vision),typeof(features)}(vision, spec, kind, grid,
            processed.original_size, processed.resized_size, timestamps, features)
    end
end

function Base.show(io::IO, media::Qwen3VLPreparedMedia)
    print(io, "Qwen3VLPreparedMedia(", media.kind, ", grid=", media.grid,
          ", tokens=", size(media.features.visual_embeddings, 2), ")")
end

# Check the complete result before slicing a mixed batch. Otherwise an
# extra column in one of the four feature matrices would be silently lost.
function _qwen3_vl_merged_features(vision, result, count)
    length(result.deepstack) == 3 ||
        throw(DimensionMismatch("expected three DeepStack features"))
    features = (; result.visual_embeddings, result.deepstack)
    for f in (features.visual_embeddings, features.deepstack...)
        size(f) == (vision.spec.out_hidden_size, count) ||
            throw(DimensionMismatch("merged features do not match the media grid"))
        eltype(f) == eltype(vision.patch_weight) &&
            get_device(f) == get_device(vision.patch_weight) ||
            throw(ArgumentError("merged features must match vision dtype and device"))
    end
    return features
end

function _qwen3_vl_process_media_item(entry, spec)
    entry.kind === :image && return _qwen3_vl_generation_process_image(entry.payload, spec)
    return qwen3_vl_process_video(entry.payload; spec, fps=entry.fps,
        frame_indices=entry.frame_indices, target_fps=entry.target_fps,
        min_frames=entry.min_frames, max_frames=entry.max_frames,
        frame_sampling=entry.frame_sampling)
end

# Grid columns and the order of merged tokens follow chat order. Only the
# still-raw entries contribute pixel columns to this request's vision pass.
function _qwen3_vl_reuse_media(vision, processed, requested, ::Type{T}) where {T}
    (; prepared, grid_thw, pixel_values) = processed
    if all(isnothing, prepared)
        return _qwen3_vl_generation_vision_features(vision, processed, requested)
    end
    length(prepared) == 1 && return only(prepared).features
    merge_unit = vision.spec.spatial_merge_size^2
    widths = [prod(column) ÷ merge_unit for column in eachcol(grid_thw)]
    raw_indices = findall(isnothing, prepared)
    fresh = if !isempty(raw_indices)
        input = (; pixel_values, grid_thw=grid_thw[:, raw_indices])
        result = _qwen3_vl_generation_vision_features(vision, input, requested)
        _qwen3_vl_merged_features(vision, result, sum(view(widths, raw_indices)))
    end
    total = sum(widths)
    function assemble(select)
        # Write directly in the decoder dtype. In mixed precision this avoids
        # building an entire Float32 batch only to convert it to BF16.
        out = similar(vision.patch_weight, T, vision.spec.out_hidden_size, total)
        source_col = dest_col = 1
        for (item, width) in zip(prepared, widths)
            source = if item === nothing
                cols = source_col:(source_col + width - 1)
                source_col += width
                view(select(fresh), :, cols)
            else
                select(item.features)
            end
            dest = view(out, :, dest_col:(dest_col + width - 1))
            if eltype(source) === T
                copyto!(dest, source)
            else
                dest .= T.(source)
            end
            dest_col += width
        end
        return out
    end
    return (; visual_embeddings=assemble(f -> f.visual_embeddings),
            deepstack=ntuple(i -> assemble(f -> f.deepstack[i]), 3))
end
