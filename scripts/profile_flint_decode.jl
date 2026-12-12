#!/usr/bin/env julia
# Capture one warmed decode step as a Chrome/Perfetto trace and Julia CPU stack profile.
using BFloat16s: BFloat16
using CUDA, JSON3, LifeAI, Profile

function save_flint_step_trace(path, trace, metadata)
    host, device = trace.host, trace.device
    syncs = findall(==("cuCtxSynchronize"), host.name)
    length(syncs) >= 2 || error("CUPTI returned no trace boundaries")
    start, stop = host.stop[first(syncs)], host.stop[last(syncs)]
    low, high = host.id[first(syncs)], host.id[last(syncs)]
    events = NamedTuple[]
    for (category, table) in (("CUDA host API", host), ("GPU", device))
        for i in eachindex(table.id)
            low < table.id[i] < high || continue
            lane = category == "GPU" ? table.stream[i] : table.tid[i]
            args = (; correlation=table.id[i], details=table.details[i])
            if category == "GPU"
                args = merge(args, (; bytes=table.size[i], device=table.device[i], context=table.context[i]))
            end
            process_id = category == "GPU" ? 2 : 1
            push!(events, (; name=table.name[i], cat=category, ph="X", pid=process_id, tid=lane,
                ts=(table.start[i]-start)*1e6, dur=(table.stop[i]-table.start[i])*1e6, args))
        end
    end
    any(event -> event.cat == "GPU", events) || error("CUPTI returned an empty device timeline")
    sort!(events; by=event -> event.ts)
    open(path, "w") do io
        JSON3.write(io, (; traceEvents=events, displayTimeUnit="ms",
            metadata=(; metadata..., profiled_wall_ms=(stop-start)*1000)))
    end
end

function profile_flint_decode(bundle, item, chunk_size, output; cuda_graph=false)
    prompt = Int.(item.prompt_ids) .+ 1
    forced = Int.(item.continuation_ids) .+ 1
    length(forced) >= 5 || throw(ArgumentError("fixture requires five forced decode tokens"))
    cache = FlintKVCache(bundle.model)
    capacity = length(prompt) + length(forced)
    for start in 1:chunk_size:length(prompt)
        stop = min(start + chunk_size - 1, length(prompt))
        hf_flint_forward(bundle.model, bundle.parameters, view(prompt, start:stop);
            cache, cache_capacity=capacity, last_only=true, output_logits=stop == length(prompt))
    end
    graph = cuda_graph ? LifeAI._flint_decode_graph(bundle.model,bundle.parameters,cache,capacity) : nothing
    step!(i) = cuda_graph ? LifeAI._flint_graph_step!(graph,forced[i]) :
        hf_flint_forward(bundle.model,bundle.parameters,view(forced,i:i);
            cache,cache_capacity=capacity,last_only=true)
    for i in 1:4
        step!(i)
    end
    CUDA.synchronize()
    Profile.init(n=2_000_000, delay=0.0005)
    Profile.clear()
    trace = CUDA.@profile external=false trace=true raw=true begin
        Profile.@profile begin
            step!(5)
            CUDA.synchronize()
        end
    end
    (cuda_graph ? graph.position : cache.tokens) == length(prompt) + 5 || error("unexpected decode cache position")
    save_flint_step_trace(output, trace, (; prompt_tokens=length(prompt), forced_step=5,
        token_id=forced[5]-1, device=CUDA.name(CUDA.device()), julia=string(VERSION),
        cuda_jl=string(pkgversion(CUDA)), precision="W4A4 token scaling, Float32 KV"))
    open(output * ".cpu.txt", "w") do io
        Profile.print(IOContext(io, :displaysize => (10000, 220)); format=:tree, C=true, sortedby=:count)
    end
    return output
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("Usage: profile_flint_decode.jl MODEL_DIR FIXTURE_JSON TRACE_JSON")
    model_dir, fixture_file, output = ARGS
    CUDA.functional() || error("CUDA is unavailable")
    CUDA.allowscalar(false)
    fixture = JSON3.read(read(fixture_file))
    bundle = load_hf_flint_nvfp4(model_dir; dtype=BFloat16, device=CUDA.cu)
    native = prepare_flint_nvfp4(bundle; activation_scaling=:token, portable_device=:cuda)
    profile_flint_decode(native, first(fixture.cases), Int(fixture.chunk_size), output)
end
