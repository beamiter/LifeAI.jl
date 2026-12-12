#!/usr/bin/env julia
# Compare each split-K partial before the attention sink and partition merge.
# Timings include device execution of 24 identical launches in a captured
# graph. Compilation, graph creation and copying the results are untimed.
using CUDA, LifeAI, Random, Statistics, JSON3
const FlintSingleExt = Base.get_extension(LifeAI,:LifeAICUDAExt)
function flint_partial_launch(::Val{false},out,q,k,v,lower,upper,offset,tile)
    window = lower == 1 ? Int32(0) : max(Int32(1),upper-lower+Int32(1))
    CUDA.@cuda threads=256 blocks=(size(q,2),1,size(out,4)) shmem=1292 FlintSingleExt._flint_long_attention_partials_kernel!(
        out,q,k,v,Int32(0),upper-Int32(1),window,Int32(0),tile,inv(sqrt(128f0)),offset)
end

function flint_partial_launch(::Val{true},out,q,k,v,lower,upper,offset,tile)
    CUDA.@cuda threads=512 blocks=(size(q,2),1,size(out,4)) FlintSingleExt._flint_single_partials_kernel!(
        out,q,k,v,lower,upper,offset,tile,inv(sqrt(128f0)))
end

function flint_partial_case(rng,live; offset=0,lower=1,heads=32,magnitude=1f0,measure=false)
    upper = live+lower-1
    q = CUDA.cu(randn(rng,Float32,128,heads,1).*magnitude)
    if live > 16000
        k = CUDA.randn(Float32,128,4,upper+offset+3)
        v = CUDA.randn(Float32,size(k)...)
    else
        k = CUDA.cu(randn(rng,Float32,128,4,max(1,upper+offset+3)).*magnitude)
        v = CUDA.cu(randn(rng,Float32,size(k)).*magnitude)
    end
    plan = FlintSingleExt._flint_long_attention_plan(128,heads,1,live,0)
    out = CUDA.zeros(Float32,130,heads,1,plan.splits)
    args = (out,q,k,v,Int32(lower),Int32(upper),Int32(offset),Int32(plan.tile_keys))
    flint_partial_launch(Val(false),args...)
    expected = Array(out)
    fill!(out,NaN32)
    flint_partial_launch(Val(true),args...)
    current = Array(out)
    reinterpret(UInt32,current) == reinterpret(UInt32,expected) ||
        error("attention partials differ for $live keys, offset $offset, lower $lower, $heads heads")
    measure || return nothing
    graphs = map((false,true)) do mode
        CUDA.instantiate(CUDA.capture() do
            for _ in 1:24
                flint_partial_launch(Val(mode),args...)
            end
        end)
    end
    samples = (Float64[],Float64[])
    GC.@preserve args begin
        for repeat in 0:12
            for index in randperm(rng,2)
                seconds = CUDA.@elapsed CUDA.launch(graphs[index])
                repeat == 0 || push!(samples[index],seconds*1e6/24)
            end
        end
    end
    before,after = median.(samples)
    println(live," keys, ",round(before;digits=3)," -> ",round(after;digits=3)," μs"); flush(stdout)
    return (; keys=live, before_us=before, after_us=after, speedup=before/after,
        reference=samples[1], parallel=samples[2])
end

function benchmark_single_attention(path)
    ispath(path) && error("choose a new report path")
    CUDA.functional() || error("CUDA required")
    CUDA.allowscalar(false)
    seed = 2026121308
    rng = Xoshiro(seed)
    CUDA.seed!(seed)
    lengths = (0,1,2,7,8,15,31,32,33,47,63,64,65,95,96,97,127,128,129,130,253,255,256,257,
        511,512,513,514,1023,1024,1025,4093,8193,16384,16385,16411,16767,32769,65537,200123,262144)
    checks = 0
    for (i,n) in enumerate(lengths)
        flint_partial_case(rng,n;offset=mod(i,5),heads=iseven(i) ? 4 : 32)
        checks += 1
        if 0 < n < 2000
            flint_partial_case(rng,n;lower=1+mod(i,13),offset=3,
                magnitude=mod(i,3)==1 ? 100f0 : mod(i,3)==2 ? 1f-6 : 0f0)
            checks += 1
        end
    end
    rows = [flint_partial_case(rng,n;measure=true) for n in
        (1,32,128,133,256,512,513,1029,4097,8197,16384,16385,32768,65537,131073,262144)]
    report = (; schema="flint-single-attention-kernel-v1", device=CUDA.name(CUDA.device()),
        julia=string(VERSION), cuda_jl=string(pkgversion(CUDA)), seed, partial_checks=checks+length(rows),
        launches_per_graph=24, paired_repeats=12, query_heads=32, kv_heads=4, head_dim=128, rows)
    open(path,"w") do io
        JSON3.pretty(io,report)
        println(io)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==1 || error("Usage: benchmark_flint_single_attention.jl REPORT_JSON")
    benchmark_single_attention(only(ARGS))
end
