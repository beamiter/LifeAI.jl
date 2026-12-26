import Downloads
using JSON3
using SHA: sha256

# The maintained mirror of runwayml/stable-diffusion-v1-5. Never follow a
# moving branch and never ask a remote index which filenames to install.
const _SD15_MANIFEST = let file = joinpath(@__DIR__, "sd15_manifest.json")
    Base.include_dependency(file)
    manifest = JSON3.read(read(file, String))
    manifest.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5" &&
        manifest.revision == "451f4fe16113bff5a5d2269ed5ad43b0592e9a14" ||
        error("unexpected bundled SD 1.5 revision")
    manifest
end
const _SD15_COMPONENTS = (:unet, :vae, :text_encoder, :safety_checker)

function _sd15_root(dir)
    root = abspath(dir)
    isdir(root) && !islink(root) || throw(ArgumentError("expected a local SD 1.5 directory: $dir"))
    # Additional tokenizer or pipeline files could override the pinned config.
    allowed = Set(spec.path for spec in _SD15_MANIFEST.files)
    folders = Set(first(split(file, '/')) for file in allowed if occursin('/', file))
    for name in readdir(root)
        path = joinpath(root, name)
        islink(path) && throw(ArgumentError("unexpected symlink: $path"))
        if name in folders
            isdir(path) || throw(ArgumentError("expected a component directory: $path"))
            for child in readdir(path)
                file = joinpath(path, child)
                "$name/$child" in allowed && !islink(file) && isfile(file) ||
                    throw(ArgumentError("unexpected SD 1.5 component file: $file"))
            end
        elseif name == ".cache" && isdir(path)
            continue
        elseif !isfile(path) || !(name in allowed || name in ("README.md", "LICENSE", ".gitattributes"))
            throw(ArgumentError("unexpected file in the SD 1.5 directory: $path"))
        end
    end
    return root
end

function _sd15_check(path, spec, verify)
    isfile(path) && !islink(path) || throw(ArgumentError("missing SD 1.5 file: $(spec.path)"))
    filesize(path) == spec.bytes || throw(ArgumentError("wrong size for $(spec.path)"))
    if verify || !haskey(spec, :header_sha256)
        bytes2hex(open(sha256, path)) == spec.sha256 ||
            throw(ArgumentError("SHA-256 mismatch for $(spec.path)"))
    end
end

function _sd15_entries(path, spec)
    # Even in fast mode authenticate the complete tensor index before parsing it.
    open(path) do io
        n = _read_le_uint64(io)
        2 <= n <= 1_048_576 || throw(ArgumentError("invalid SD 1.5 header size in $(spec.path)"))
        seekstart(io)
        bytes2hex(sha256(read(io, 8 + Int(n)))) == spec.header_sha256 ||
            throw(ArgumentError("unexpected SD 1.5 tensor index in $(spec.path)"))
    end
    return _safetensors_entries(path; dtypes=Dict("F16" => 2, "I64" => 8))
end

function _sd15_component(root, component)
    component in _SD15_COMPONENTS || throw(ArgumentError("unknown SD 1.5 component $component"))
    spec = only(f for f in _SD15_MANIFEST.files if haskey(f, :header_sha256) &&
                startswith(f.path, "$component/"))
    path = joinpath(root, spec.path)
    return path, spec
end

function _sd15_summary(root, verified)
    (; model_id, revision, files) = _SD15_MANIFEST
    components = NamedTuple{_SD15_COMPONENTS}(map(_SD15_COMPONENTS) do component
        path, spec = _sd15_component(root, component)
        entries, _ = _sd15_entries(path, spec)
        (; file=spec.path, tensors=length(entries), elements=sum(e -> prod(e.shape), entries),
           fp16=count(e -> e.dtype == "F16", entries), int64=count(e -> e.dtype == "I64", entries))
    end)
    return (; dir=root, model_id, revision, bytes=sum(f -> f.bytes, files), verified, components)
end

"""
    inspect_sd15_weights(dir; verify=true)

Check the pinned FP16 Diffusers snapshot offline. Return its absolute path,
model ID, revision, byte count, verification mode and tensor counts per
component. With `verify=false`, skip hashing the tensor payloads only. Use
this faster mode only after a full check of a trusted, unchanged snapshot.
"""
function inspect_sd15_weights(dir::AbstractString; verify::Bool=true)
    root = _sd15_root(dir)
    for spec in _SD15_MANIFEST.files
        _sd15_check(joinpath(root, spec.path), spec, verify)
    end
    return _sd15_summary(root, verify)
end

function _sd15_read_tensor(path, entries, base, name)
    i = findfirst(e -> e.name == name, entries)
    isnothing(i) && throw(ArgumentError("no SD 1.5 tensor named $name in $path"))
    entry = entries[i]
    data = open(path) do io
        seek(io, base + entry.data_start)
        words = entry.dtype == "F16" ? Vector{UInt16}(undef, prod(entry.shape)) :
                                      Vector{Int64}(undef, prod(entry.shape))
        read!(io, words)
        map!(ltoh, words, words)
        entry.dtype == "F16" ? reinterpret(Float16, words) : words
    end
    return _semantic_array(data, entry.shape)
end

"""
    load_sd15_tensor(dir, component::Symbol, name; verify=true)

Read one named tensor from `:unet`, `:vae`, `:text_encoder` or
`:safety_checker` in the original PyTorch axis order. The result contains
Float16 weights or Int64 position indices. Only the selected component's
file is checked. Use `verify=false` to skip hashing the payload of a
previously verified file, while still checking file size and index.
"""
function load_sd15_tensor(dir::AbstractString, component::Symbol, name::AbstractString;
                          verify::Bool=true)
    path, spec = _sd15_component(_sd15_root(dir), component)
    _sd15_check(path, spec, verify)
    entries, base = _sd15_entries(path, spec)
    return _sd15_read_tensor(path, entries, base, name)
end

# Stream directly to a staging file. Retry only the current byte range after
# a transient transport failure. Downloads has no total transfer time limit.
function _sd15_transfer(request, io, url, bytes, chunk_bytes)
    start = 0
    while start < bytes
        stop = start + min(chunk_bytes, bytes - start) - 1
        headers = Pair{String,String}[]
        chunk_bytes < bytes && push!(headers, "Range" => "bytes=$start-$stop")
        for attempt in 1:3
            truncate(io, start)
            seek(io, start)
            response = try
                request(url; output=io, headers)
            catch err
                err isa Downloads.RequestError && attempt < 3 || rethrow()
                sleep(attempt)
                continue
            end
            if response.status == 200 && start == 0 && position(io) == bytes
                return # The server may ignore Range and send the complete file.
            elseif response.status == 206 && position(io) == stop + 1
                any(h -> lowercase(first(h)) == "content-range" &&
                         last(h) == "bytes $start-$stop/$bytes", response.headers) ||
                    throw(ArgumentError("incorrect Content-Range for $url"))
                break
            elseif attempt < 3 && (response.status in (408, 429) || response.status >= 500)
                sleep(attempt)
            else
                throw(ArgumentError("unexpected HTTP $(response.status) or byte count for $url"))
            end
        end
        start = stop + 1
    end
end

function _sd15_fetch(request, path, spec, chunk_bytes)
    (; model_id, revision) = _SD15_MANIFEST
    url = "https://huggingface.co/$model_id/resolve/$revision/$(spec.path)"
    folder = mkpath(dirname(path))
    mktempdir(folder) do temp
        staging = joinpath(temp, "download")
        open(staging, "w") do io
            _sd15_transfer(request, io, url, spec.bytes, chunk_bytes)
        end
        _sd15_check(staging, spec, true)
        mv(staging, path)
    end
end

"""
    download_sd15_weights(dir; chunk_bytes=32 * 1024^2)

Download the pinned Stable Diffusion v1.5 FP16 Diffusers files to a dedicated
directory. Existing files must match their published checksums. Never
overwrite mismatched files. Retry interrupted HTTP ranges and reuse fully
verified files on subsequent invocations. Return the same summary as
[`inspect_sd15_weights`](@ref). The complete download needs about 2.75 GB.
"""
function download_sd15_weights(dir::AbstractString; chunk_bytes=32 * 1024^2)
    chunk_bytes isa Integer && !(chunk_bytes isa Bool) && 1 <= chunk_bytes <= typemax(Int) ||
        throw(ArgumentError("chunk_bytes must be a positive integer"))
    ispath(dir) || mkpath(dir)
    root = _sd15_root(dir)
    missing = JSON3.Object[]
    for spec in _SD15_MANIFEST.files
        path = joinpath(root, spec.path)
        if isfile(path)
            _sd15_check(path, spec, true)
        else
            push!(missing, spec)
        end
    end
    for spec in missing
        _sd15_fetch(Downloads.request, joinpath(root, spec.path), spec, Int(chunk_bytes))
    end
    return _sd15_summary(root, true)
end
