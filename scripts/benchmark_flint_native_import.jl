#!/usr/bin/env julia
# Hold the file order, native layout, validation, copies and synchronization
# fixed. Compare a new staging area per projection with one per import.
using CUDA, JSON3, LifeAI, SHA, Statistics

function flint_import_sample(reader,shapes)
    # Use complete expert triples for every fourth expert in the first
    # sparse layer, plus its shared expert. Preserve physical shard order.
    layers = Int[]
    for name in keys(shapes)
        m = match(r"^model\.layers\.(\d+)\.mlp\.experts\.0\.",name)
        m === nothing || push!(layers,parse(Int,first(m.captures)))
    end
    prefix = "model.layers.$(minimum(layers)).mlp."
    selected = String[]
    for name in keys(shapes)
        startswith(name,prefix) && LifeAI._flint_quantizable(name) || continue
        m = match(r"\.experts\.(\d+)\.",name)
        if occursin(".shared_expert.",name) || (m !== nothing && parse(Int,m[1]) % 4 == 0)
            push!(selected,name)
        end
    end
    length(selected) == 195 || error("expected 64 routed experts and one shared expert")
    sort!(selected; by=n -> (reader.locations[n].path,reader.locations[n].data_start))
    return selected
end

function flint_import_pass(reader,shapes,selected,reuse,digest)
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    pool = ext._FlintImportBuffers()
    check = SHA.SHA2_256_CTX()
    bytes = 0
    for shard in unique(reader.locations[n].path for n in selected)
        open(shard) do io
            for name in selected
                reader.locations[name].path == shard || continue
                buffers = reuse ? pool : ext._FlintImportBuffers()
                w = ext._flint_stream_projection(io,shard,reader,name,shapes[name][2],
                    ext._FLINT_IMPORT_CHUNK_BYTES,:token,true,buffers)
                try
                    bytes += native_nvfp4_stats(w).prepared_weight_bytes
                    if digest
                        SHA.update!(check,vec(Array(w.packed)))
                        SHA.update!(check,Array(w.scales))
                        SHA.update!(check,reinterpret(UInt8,[w.weight.global_scale]))
                    end
                finally
                    close(w)
                end
            end
        end
    end
    CUDA.synchronize()
    return (; bytes, hash=bytes2hex(SHA.digest!(check)))
end

function benchmark_flint_import(model_dir,output)
    ispath(output) && error("choose a new report path")
    CUDA.functional() && native_nvfp4_supported() || error("native FP4 required")
    CUDA.allowscalar(false)
    reader = open_safetensors_reader(model_dir)
    shapes = flint_expected_tensor_shapes(load_hf_flint_config(model_dir))
    LifeAI._verify_flint_nvfp4_checkpoint(reader,shapes)
    selected = flint_import_sample(reader,shapes)
    reference = flint_import_pass(reader,shapes,selected,false,true)
    optimized = flint_import_pass(reader,shapes,selected,true,true)
    reference == optimized || error("different prepared bytes")
    rows = Dict("fresh"=>NamedTuple[], "reuse"=>NamedTuple[])
    for repeat in 0:6
        for (position,reuse) in enumerate(isodd(repeat) ? (false,true) : (true,false))
            mode = reuse ? "reuse" : "fresh"
            GC.gc(true)
            CUDA.reclaim()
            CUDA.synchronize()
            run = @timed flint_import_pass(reader,shapes,selected,reuse,false)
            run.value.bytes == reference.bytes || error("different projection count")
            trial = (;position, seconds=run.time, gc_s=run.gctime, julia_allocated_bytes=run.bytes)
            println(repeat," ",mode," ",JSON3.write(trial));flush(stdout)
            repeat == 0 || push!(rows[mode],trial)
        end
    end
    summary = Dict(mode=>(; median_s=median(t.seconds for t in trials),
        median_gc_s=median(t.gc_s for t in trials),
        median_julia_allocated_bytes=median(t.julia_allocated_bytes for t in trials))
        for (mode,trials) in rows)
    report = (; schema="flint-import-buffers-v1", julia=string(VERSION),
        cuda_jl=string(pkgversion(CUDA)), device=CUDA.name(CUDA.device()),
        revision=JSON3.read(read(joinpath(model_dir,".verified-download.json"))).revision,
        projections=length(selected), names_sha256=bytes2hex(sha256(join(selected,"\n"))),
        prepared_bytes=reference.bytes, prepared_sha256=reference.hash, summary, trials=rows,
        faster_reuse_pairs=sum(b.seconds < a.seconds for (a,b) in zip(rows["fresh"],rows["reuse"])))
    open(output,"w") do io
        JSON3.pretty(io,report)
        println(io)
    end
    return report
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("Usage: benchmark_flint_native_import.jl MODEL_DIR REPORT_JSON")
    benchmark_flint_import(ARGS...)
end
