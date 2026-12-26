using JSON3
using FileIO, ImageIO
using ColorTypes: Colorant, RGB, alpha, red, green, blue
using Random: AbstractRNG, randperm

"""
    ImageCaptionDataset(manifest; image_size=256, root=dirname(abspath(manifest)))

Index a UTF-8 JSONL manifest of local PNG and JPEG photographs. Each nonempty
line supplies an `image` path relative to `root` and a nonempty `caption`.
The aliases `file_name` and `text` are accepted. Paths must stay inside the
root, including after resolving symbolic links. Repeated images are allowed.

The constructor checks metadata and file existence. Only
[`image_caption_batch`](@ref) decodes images. `image_size` is an integer
or a pair (height, width).
"""
struct ImageCaptionDataset
    root::String
    paths::Vector{String}
    captions::Vector{String}
    image_size::NTuple{2,Int}
end

Base.length(data::ImageCaptionDataset) = length(data.captions)

function _caption_path(root, path)
    (isabspath(path) || occursin(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", path) ||
     ".." in splitpath(path) || occursin('\0', path)) &&
        throw(ArgumentError("image must be a relative path without '..'"))
    lowercase(splitext(path)[2]) in (".jpg", ".jpeg", ".png") ||
        throw(ArgumentError("expected a PNG or JPEG image: $path"))
    candidate = joinpath(root, path)
    isfile(candidate) || throw(ArgumentError("image file not found: $path"))
    resolved = realpath(candidate)
    relative = relpath(resolved, root)
    (isabspath(relative) || first(splitpath(relative)) == "..") &&
        throw(ArgumentError("image escapes the dataset root: $path"))
    return resolved
end

function _caption_field(record, name, alias)
    if haskey(record, name) && haskey(record, alias) && !isequal(record[name], record[alias])
        throw(ArgumentError("conflicting $name and $alias fields"))
    end
    value = get(record, name, get(record, alias, nothing))
    value isa AbstractString && !isempty(strip(value)) ||
        throw(ArgumentError("expected a nonempty string for $name or $alias"))
    return String(value)
end

function _caption_positive_int(value, name)
    value isa Integer && !(value isa Bool) && 1 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a positive integer"))
    return Int(value)
end

function ImageCaptionDataset(manifest::AbstractString; image_size=256,
                             root::AbstractString=dirname(abspath(manifest)))
    dims = image_size isa Integer ? (image_size, image_size) : image_size
    dims isa Tuple && length(dims) == 2 ||
        throw(ArgumentError("image_size must be an integer or a (height, width) pair"))
    shape = map(v -> _caption_positive_int(v, "image_size"), dims)
    prod(big, shape) <= typemax(Int) ÷ (3 * sizeof(Float32)) ||
        throw(ArgumentError("image dimensions exceed host range"))
    isfile(manifest) || throw(ArgumentError("missing JSONL manifest: $manifest"))
    isdir(root) || throw(ArgumentError("missing dataset root: $root"))
    directory = realpath(root)
    paths, captions = String[], String[]
    open(manifest) do io
        for (line_no, line) in enumerate(eachline(io))
            content = strip(line)
            isempty(content) && continue
            try
                isvalid(line) || throw(ArgumentError("expected UTF-8"))
                record = only(JSON3.read(codeunits(content); jsonlines=true))
                record isa JSON3.Object || throw(ArgumentError("expected a JSON object"))
                path = replace(_caption_field(record, :image, :file_name), '\\' => '/')
                caption = _caption_field(record, :caption, :text)
                _caption_path(directory, path)
                push!(paths, path)
                push!(captions, caption)
            catch err
                err isa ArgumentError || rethrow()
                throw(ArgumentError("$manifest:$line_no: $(sprint(showerror, err))"))
            end
        end
    end
    isempty(paths) && throw(ArgumentError("empty image-caption manifest"))
    return ImageCaptionDataset(directory, paths, captions, shape)
end

"""
    image_caption_indices(rng, dataset; batch_size, shuffle=true, drop_last=false)

Partition one permutation of the dataset into batches of one-based indices.
Pass the RNG again to draw a new epoch. Setting `shuffle=false` preserves
manifest order without consuming random numbers.
"""
function image_caption_indices(rng::AbstractRNG, data::ImageCaptionDataset;
                               batch_size, shuffle::Bool=true, drop_last::Bool=false)
    n = _caption_positive_int(batch_size, "batch_size")
    order = shuffle ? randperm(rng, length(data)) : collect(1:length(data))
    drop_last && resize!(order, length(order) - length(order) % n)
    return Iterators.partition(order, n)
end

# Map output pixel centers to a centered crop, sampling only the needed taps.
function _caption_axis(input, output, scale)
    return map(1:output) do i
        x = clamp((input + 1) / 2 + (i - (output + 1) / 2) * scale, 1, input)
        low = floor(Int, x)
        return low, min(low + 1, input), Float32(x - low)
    end
end

function _caption_rgb(pixel)
    rgb = convert(RGB{Float32}, pixel)
    opacity = Float32(alpha(pixel))
    # Composite transparency on white before filtering to avoid color fringes.
    return map(c -> (1f0 - opacity) + opacity * c, (red(rgb), green(rgb), blue(rgb)))
end

function _caption_resize!(dest, image)
    image isa AbstractMatrix{<:Colorant} && !isempty(image) ||
        throw(ArgumentError("expected a nonempty two-dimensional color or grayscale image"))
    Base.require_one_based_indexing(image)
    h, w = size(dest, 1), size(dest, 2)
    scale = min(size(image, 1) / h, size(image, 2) / w)
    rows = _caption_axis(size(image, 1), h, scale)
    cols = _caption_axis(size(image, 2), w, scale)
    for j in 1:w, i in 1:h
        i0, i1, a = rows[i]
        j0, j1, b = cols[j]
        p00, p01 = _caption_rgb(image[i0, j0]), _caption_rgb(image[i0, j1])
        p10, p11 = _caption_rgb(image[i1, j0]), _caption_rgb(image[i1, j1])
        for c in 1:3
            top = (1f0 - b) * p00[c] + b * p01[c]
            bottom = (1f0 - b) * p10[c] + b * p11[c]
            dest[i, j, c] = clamp((1f0 - a) * top + a * bottom, 0f0, 1f0)
        end
    end
    return dest
end

"""
    image_caption_batch(dataset, indices=1:length(dataset))

Return `(; images, captions, indices)`. Decode only the selected rows into a
CPU Float32 RGB array (height, width, 3, batch) in [0, 1]. Crop centrally
to the target aspect ratio and sample bilinearly. Grayscale is replicated
and transparent pixels are composited onto white. Preserve the requested
order and repetitions, including the batch axis for one image.
"""
function image_caption_batch(data::ImageCaptionDataset, indices=1:length(data))
    rows = indices isa Integer ? (indices,) : indices
    rows isa Union{Tuple,AbstractVector} && !isempty(rows) ||
        throw(ArgumentError("expected a nonempty sequence of row indices"))
    ids = Int[]
    for i in rows
        i isa Integer && !(i isa Bool) || throw(ArgumentError("expected integer row indices"))
        1 <= i <= length(data) || throw(BoundsError(data.captions, i))
        push!(ids, Int(i))
    end
    prod(data.image_size) <= typemax(Int) ÷ (3 * sizeof(Float32)) ÷ length(ids) ||
        throw(ArgumentError("batch dimensions exceed host range"))
    images = Array{Float32}(undef, data.image_size..., 3, length(ids))
    for (b, i) in enumerate(ids)
        path = _caption_path(data.root, data.paths[i])
        _caption_resize!(view(images, :, :, :, b), FileIO.load(path))
    end
    return (; images, captions=data.captions[ids], indices=ids)
end
