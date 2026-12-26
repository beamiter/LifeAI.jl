using Random: Xoshiro, randperm

# The snapshot only accepts pinned files. A misplaced output would prevent
# every subsequent verified load, even if no original file were overwritten.
function _sd15_artifact_path(root, path)
    output = abspath(path)
    ancestor = dirname(output)
    while !ispath(ancestor)
        parent = dirname(ancestor)
        parent == ancestor && throw(ArgumentError("no accessible output directory"))
        ancestor = parent
    end
    relative = relpath(realpath(ancestor), realpath(root))
    (isabspath(relative) || first(splitpath(relative)) == "..") ||
        throw(ArgumentError("save SD 1.5 outputs outside the pretrained model directory"))
    return output
end

function _sd15_stage_images(file, data, rows, n)
    open(file, "w") do io
        for ids in Iterators.partition(rows, n)
            batch = image_caption_batch(data, ids)
            # Julia HWCB -> row-major NHWC. Float32 preserves the bilinear crop.
            rgb = permutedims(batch.images, (3, 2, 1, 4))
            words = reinterpret(UInt32, vec(rgb))
            map!(htol, words, words)
            write(io, words)
        end
    end
end

"""
    train_sd15_lora(pipe, data, output; steps=100, seed=188,
        learning_rate=1e-4, rank=4, batch_size=1, gradient_checkpointing=true)

Fit a fresh low-rank adapter for every U-Net attention query, key, value
and output projection. Train only the FP32 LoRA factors with alpha=rank.
Writes a new Diffusers-format `.safetensors` file and returns its absolute
path as `output`, per-step losses and resource statistics. The original
pipeline can be reused for either base or adapted inference.

Supply an [`ImageCaptionDataset`](@ref) with height and width divisible
by eight. For a partial epoch, sample a reproducible subset without
replacement. Images are staged in a temporary file in decoding batches.
"""
function train_sd15_lora(pipe::SD15Pipeline, data::ImageCaptionDataset, output::AbstractString;
        steps=100, seed=188, learning_rate=1e-4, rank=4, batch_size=1,
        gradient_checkpointing::Bool=true)
    isopen(pipe) || throw(ArgumentError("SD 1.5 session is closed"))
    output = _sd15_artifact_path(pipe.info.dir, output)
    endswith(output, ".safetensors") && !(ispath(output) || islink(output)) ||
        throw(ArgumentError("output must be a new .safetensors file"))
    steps = _transformer_positive_host_int(steps, "steps")
    seed = _sd15_seed(seed)
    rank = _transformer_positive_host_int(rank, "rank")
    rank <= 320 || throw(ArgumentError("rank exceeds the smallest projection width"))
    learning_rate = _sd15_real(learning_rate, "learning_rate")
    Float32(learning_rate) > 0 || throw(ArgumentError("learning_rate must be positive"))
    n = length(data)
    n > 0 || throw(ArgumentError("expected a nonempty image-caption dataset"))
    batch_size = min(_transformer_positive_host_int(batch_size, "batch_size"), n)
    rows = steps >= cld(n, batch_size) ? (1:n) :
           randperm(Xoshiro(seed), n)[1:steps * batch_size]
    height, width = _sd15_shape(data.image_size..., length(rows))
    options = (; output, seed, steps, rank, learning_rate, batch_size, gradient_checkpointing)
    return mktempdir() do tmp
        pixels = joinpath(tmp, "train.f32")
        _sd15_stage_images(pixels, data, rows, batch_size)
        result = _sd15_request(pipe, (; action="train", options, height, width,
                                       pixels, captions=data.captions[rows]))
        losses = collect(Float64, result.losses)
        length(losses) == steps && all(isfinite, losses) && isfile(output) ||
            error("incomplete SD 1.5 LoRA training result")
        return (; output, losses, steps, seed, rank, result.alpha, result.trainable_parameters,
                result.encoded_samples, result.prediction_type, result.seconds, result.peak_gpu_bytes)
    end
end

"""
    load_sd15_lora(path, projection)

Load the two Float32 matrices for one attention projection of a LifeAI
SD 1.5 adapter. Use a U-Net name without the `unet.` prefix or `.weight`
suffix, e.g. `"mid_block.attentions.0.transformer_blocks.0.attn2.to_k"`.
The returned `(; down, up)` matrices are in (output, input) order.
"""
function load_sd15_lora(path::AbstractString, projection::AbstractString)
    isfile(path) && endswith(path, ".safetensors") ||
        throw(ArgumentError("expected a local LoRA .safetensors file"))
    entries, base = _safetensors_entries(path)
    function matrix(direction)
        key = "unet.$projection.lora.$direction.weight"
        i = findfirst(e -> e.name == key, entries)
        isnothing(i) && throw(ArgumentError("adapter has no $key"))
        entry = entries[i]
        entry.dtype == "F32" && length(entry.shape) == 2 && all(>(0), entry.shape) ||
            throw(ArgumentError("expected a Float32 matrix for $key"))
        raw = open(path) do io
            seek(io, base + entry.data_start)
            read(io, entry.data_stop - entry.data_start)
        end
        length(raw) == entry.data_stop - entry.data_start || error("truncated adapter: $key")
        A = _decode_safetensors_values(raw, entry.dtype, entry.shape; target_dtype=Float32)
        all(isfinite, A) || throw(ArgumentError("non-finite weights in $key"))
        return A
    end
    down, up = matrix("down"), matrix("up")
    size(down, 1) == size(up, 2) || throw(DimensionMismatch("inconsistent adapter rank"))
    return (; down, up)
end

"""
    sd15_lora_projection(weight, x, adapter; scale=1)

Apply the low-rank residual without materializing a merged weight. Use
`load_sd15_tensor` for the pretrained projection and `load_sd15_lora` for
the two trainable matrices. Inputs are (features, tokens). For GPU execution
place all arrays on the same device. Supports differentiation through both
low-rank factors. LifeAI adapters use alpha=rank.
"""
function sd15_lora_projection(weight::AbstractMatrix, x::AbstractMatrix, adapter; scale=1)
    a = _sd15_real(scale, "scale")
    size(adapter.up, 1) == size(weight, 1) && size(adapter.down, 2) == size(weight, 2) ||
        throw(DimensionMismatch("adapter must match the base projection"))
    T = promote_type(eltype(weight), eltype(x), eltype(adapter.down), eltype(adapter.up))
    cast(A) = eltype(A) == T ? A : T.(A)
    inputs = cast(x)
    return cast(weight) * inputs .+ T(a) .* (cast(adapter.up) * (cast(adapter.down) * inputs))
end
