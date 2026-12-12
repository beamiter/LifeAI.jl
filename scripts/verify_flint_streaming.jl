#!/usr/bin/env julia
# Compare the largest checkpoint tensors with their native GPU representation.
# Feed small blocks to SHA-256 rather than reconstructing the full embedding.
using BFloat16s: BFloat16
using CUDA, LifeAI, JSON3, SHA

function flint_shard_digest(location)
    open(location.path) do io
        seek(io,location.data_base+location.data_start)
        remaining = location.data_stop-location.data_start
        buffer = Vector{UInt8}(undef,min(remaining,4*1024*1024))
        ctx = SHA.SHA2_256_CTX()
        while remaining > 0
            n = min(length(buffer),remaining)
            readbytes!(io,buffer,n;all=true) == n || error("incomplete safetensors data")
            SHA.update!(ctx,view(buffer,1:n))
            remaining -= n
        end
        return bytes2hex(SHA.digest!(ctx))
    end
end

function flint_embedding_digest(embedding)
    rows,width = size(embedding)
    ctx = SHA.SHA2_256_CTX()
    # Flatten transposed blocks back into the row-major order on disk.
    copybuf = CUDA.CuArray{BFloat16}(undef,1024,width)
    for first in 1:1024:rows
        n = min(rows-first+1,1024)
        @views copybuf[1:n,:] .= embedding[first:first+n-1,:]
        host = Array(copybuf)
        raw = permutedims(view(host,1:n,:))
        SHA.update!(ctx,reinterpret(UInt8,vec(raw)))
    end
    return bytes2hex(SHA.digest!(ctx))
end

function flint_head_digests(w)
    rows,width = size(w)
    rows % 128 == width % 64 == 0 || error("expected an aligned released head")
    packed = SHA.SHA2_256_CTX()
    scales = SHA.SHA2_256_CTX()
    blocks = width ÷ 16
    for first in 1:1024:rows
        n = min(rows-first+1,1024)
        bytes = Array(view(w.packed,:,first:first+n-1))
        SHA.update!(packed,vec(bytes))
        tile = Array(view(w.scales,(first-1)*blocks+1:(first+n-1)*blocks))
        # Independent inverse using the five physical dimensions, without
        # calling the importer's scale offset or the native export method.
        physical = reshape(tile,4,4,32,blocks÷4,n÷128)
        logical = permutedims(physical,(1,4,3,2,5))
        SHA.update!(scales,vec(logical))
    end
    return bytes2hex(SHA.digest!(packed)),bytes2hex(SHA.digest!(scales))
end

function verify_flint_streaming(model_dir,output)
    ispath(output) && error("choose a new report path")
    CUDA.functional() && native_nvfp4_supported() || error("native CUDA FP4 required")
    CUDA.allowscalar(false)
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    limit = ext._FLINT_IMPORT_CHUNK_BYTES
    reader = open_safetensors_reader(model_dir)
    config = load_hf_flint_config(model_dir)
    LifeAI._verify_flint_nvfp4_checkpoint(reader,flint_expected_tensor_shapes(config))
    embed, head = "model.embed_tokens.weight","lm_head.weight"
    names = [embed,head,head*"_scale",head*"_scale_2"]
    locations = Dict(n=>LifeAI._reader_location(reader,n) for n in names)
    locations[embed].dtype == "BF16" || error("the storage audit expects a BF16 embedding")
    location = locations[embed]
    GC.gc(true)
    before = Sys.maxrss()
    embedding = open(location.path) do io
        ext._flint_stream_float_matrix(io,location.path,location,embed,BFloat16,limit)
    end
    weight = open(locations[head].path) do io
        ext._flint_stream_projection(io,locations[head].path,reader,head,
            config.hidden_size,limit,:token,true)
    end
    after = Sys.maxrss()
    try
        actual = Dict{String,String}()
        actual[embed] = flint_embedding_digest(embedding)
        actual[head],actual[head*"_scale"] = flint_head_digests(weight)
        actual[head*"_scale_2"] = bytes2hex(sha256(reinterpret(UInt8,[weight.weight.global_scale])))
        records = NamedTuple[]
        for name in names
            info = locations[name]
            digest = flint_shard_digest(info)
            digest == actual[name] || error("native byte mismatch for $name")
            push!(records,(; name, shape=info.shape, bytes=info.data_stop-info.data_start, sha256=digest))
            println("Verified ",name," ",digest); flush(stdout)
        end
        report = (; schema="flint-staged-import-v1", staging_bytes=limit, records,
            revision=JSON3.read(read(joinpath(model_dir,".verified-download.json"))).revision,
            device=CUDA.name(CUDA.device()), julia=string(VERSION), cuda_jl=string(pkgversion(CUDA)),
            process_peak_rss_before_import=before, process_peak_rss_after_import=after)
        open(output,"w") do io
            JSON3.pretty(io,report)
            println(io)
        end
    finally
        close(weight)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: verify_flint_streaming.jl MODEL_DIR REPORT_JSON")
    verify_flint_streaming(ARGS...)
end
