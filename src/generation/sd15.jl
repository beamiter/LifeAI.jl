using JSON3

"""
    SD15Pipeline

A resident SD 1.5 Diffusers worker, shared by inference and LoRA training.
Use [`load_sd15`](@ref) with a do-block or call `close(pipe)` to release
the model. `pipe.info` records the resolved device, dtype and PyTorch version.
"""
struct SD15Pipeline
    worker::Base.Process
    info::NamedTuple
    lock::ReentrantLock
end

Base.isopen(pipe::SD15Pipeline) = process_running(pipe.worker) && isopen(pipe.worker.in)

function _sd15_shutdown(worker)
    close(worker.in)
    # EOF is the normal exit path. An interrupted request may still be computing.
    timer = Timer(5) do _
        process_running(worker) && kill(worker)
    end
    try
        wait(worker)
    finally
        close(timer)
        close(worker)
    end
end

function Base.close(pipe::SD15Pipeline)
    lock(pipe.lock) do
        isopen(pipe) && _sd15_shutdown(pipe.worker)
    end
    return nothing
end

function _sd15_exchange(worker, request)
    println(worker, JSON3.write(request))
    flush(worker)
    line = readline(worker)
    isempty(line) && error("SD 1.5 worker exited without a response. Check Python dependencies and available memory.")
    response = JSON3.read(line)
    response.ok === true || error("SD 1.5 worker failed: $(response.error)")
    return response
end

function _sd15_request(pipe, request)
    lock(pipe.lock) do
        isopen(pipe) || throw(ArgumentError("SD 1.5 session is closed"))
        try
            return _sd15_exchange(pipe.worker, request)
        catch
            _sd15_shutdown(pipe.worker)
            rethrow()
        end
    end
end

"""
    load_sd15([f,] dir; device=:auto, dtype=:auto, threads=0,
              python=get(ENV, "LIFEAI_SD15_PYTHON", "python3"))

Verify the pinned local [`download_sd15_weights`](@ref) snapshot and load all
components, including the safety checker, into a local Python worker. Install
`scripts/sd15/requirements.txt` in the selected Python environment first.
No Python packages are needed to import LifeAI or inspect the weights.

Use `:cpu` for Float32, `:cuda` or `"cuda:N"` for CUDA (default Float16).
Only `:auto` falls back to CPU. An explicit GPU request fails if unavailable.
Use `threads` to limit CPU threads. A backend error closes the session.
"""
function load_sd15(dir::AbstractString; device=:auto, dtype=:auto, threads=0,
                   python::AbstractString=get(ENV, "LIFEAI_SD15_PYTHON", "python3"))
    device = string(device)
    dtype = string(dtype)
    occursin(r"^(?:auto|cpu|cuda(?::[0-9]+)?)\z", device) ||
        throw(ArgumentError("device must be auto, cpu, cuda or cuda:N"))
    dtype in ("auto", "float16", "bfloat16", "float32") ||
        throw(ArgumentError("unsupported SD 1.5 precision"))
    device == "cpu" && !(dtype in ("auto", "float32")) &&
        throw(ArgumentError("SD 1.5 CPU execution needs float32"))
    threads = _strict_host_int(threads, "threads")
    threads >= 0 || throw(ArgumentError("threads must be nonnegative"))
    snapshot = inspect_sd15_weights(dir)
    script = normpath(joinpath(@__DIR__, "..", "..", "scripts", "sd15", "worker.py"))
    worker = open(`$python -I -u $script`, "r+")
    try
        ready = _sd15_exchange(worker, (; snapshot.dir, device, dtype, threads))
        info = (; snapshot.dir, snapshot.model_id, snapshot.revision, ready.device, ready.dtype,
                ready.gpu, ready.torch, ready.threads, ready.seconds)
        return SD15Pipeline(worker, info, ReentrantLock())
    catch
        _sd15_shutdown(worker)
        rethrow()
    end
end

function load_sd15(f::Function, dir::AbstractString; kwargs...)
    pipe = load_sd15(dir; kwargs...)
    try
        return f(pipe)
    finally
        close(pipe)
    end
end

function _sd15_shape(height, width, count)
    dims = (_strict_host_int(height, "height"), _strict_host_int(width, "width"))
    all(d -> d >= 8 && d % 8 == 0, dims) ||
        throw(ArgumentError("height and width must be positive multiples of 8"))
    prod(big, dims) * count * 3 * sizeof(Float32) <= typemax(Int) ||
        throw(ArgumentError("SD 1.5 image batch exceeds host range"))
    return dims
end

function _sd15_seed(seed)
    value = _strict_host_int(seed, "seed")
    value >= 0 || throw(ArgumentError("seed must be nonnegative"))
    return value
end

function _sd15_real(x, name)
    x isa Real && !(x isa Bool) && isfinite(Float32(x)) ||
        throw(ArgumentError("$name must be finite in Float32"))
    return Float64(x)
end

function _sd15_read_rgb(path, height, width, n)
    filesize(path) == height * width * 3 * n || error("unexpected SD 1.5 image byte count")
    bytes = reshape(read(path), 3, width, height, n)
    return Float32.(PermutedDimsArray(bytes, (3, 2, 1, 4))) ./ 255f0
end

"""
    sd15_generate(pipe, prompts; seed=186, steps=25, height=512, width=512,
                  guidance_scale=7.5, negative_prompts=nothing,
                  adapter=nothing, adapter_scale=1)

Generate RGB images using DDIM and the pretrained CLIP tokenizer. Batch items
share the initial noise. Returns Float32 HWCB `images` in [0,1], per-image
`nsfw` flags, seed, elapsed worker seconds and peak GPU allocated bytes.
`adapter` is a local U-Net LoRA file produced by [`train_sd15_lora`](@ref).
Its effect is limited to this call. For SD 1.5 prefer short English prompts.
"""
function sd15_generate(pipe::SD15Pipeline, prompts; seed=186, steps=25, height=512,
        width=512, guidance_scale=7.5, negative_prompts=nothing, adapter=nothing, adapter_scale=1)
    texts = _clip_prompts(prompts)
    n = length(texts)
    height, width = _sd15_shape(height, width, n)
    seed = _sd15_seed(seed)
    steps = _strict_host_int(steps, "steps")
    1 <= steps <= 1000 || throw(ArgumentError("DDIM requires 1 to 1000 steps"))
    guidance_scale = _sd15_real(guidance_scale, "guidance_scale")
    guidance_scale >= 0 || throw(ArgumentError("guidance_scale must be nonnegative"))
    adapter_scale = _sd15_real(adapter_scale, "adapter_scale")
    if !isnothing(negative_prompts)
        guidance_scale > 1 || throw(ArgumentError("negative prompts require guidance_scale > 1"))
        negative_prompts isa AbstractString || length(_clip_prompts(negative_prompts)) == n ||
            throw(DimensionMismatch("expected one negative prompt per image"))
    end
    if !isnothing(adapter)
        adapter isa AbstractString && endswith(adapter, ".safetensors") && isfile(adapter) ||
            throw(ArgumentError("expected a local LoRA .safetensors file"))
        adapter = abspath(adapter)
    end
    options = (; prompts=texts, seed, steps, guidance_scale, negative_prompts, height,
               width, adapter, adapter_scale)
    return mktempdir() do tmp
        pixels = joinpath(tmp, "rgb.u8")
        result = _sd15_request(pipe, (; action="generate", pixels, options))
        length(result.nsfw) == n || error("incomplete safety check result")
        images = _sd15_read_rgb(pixels, height, width, n)
        return (; images, nsfw=collect(Bool, result.nsfw), seed,
                result.seconds, result.peak_gpu_bytes)
    end
end
