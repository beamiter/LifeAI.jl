using CUDA, LifeAI, Random, Test

CUDA.functional() || error("CUDA required for single-token attention")
CUDA.allowscalar(false)

function flint_single_compare(q,k,v,sinks,first_key,position,window)
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    @test ext._flint_parallel_attention(q,k)
    reference = Base.ScopedValues.with(ext._FLINT_PARALLEL_ATTENTION=>false) do
        @test !ext._flint_parallel_attention(q,k)
        Array(LifeAI._flint_attention_long(q,k,v,sinks,first_key,position,window))
    end
    @test ext._flint_parallel_attention(q,k)
    actual = Array(LifeAI._flint_attention_long(q,k,v,sinks,first_key,position,window))
    @test reinterpret(UInt32,vec(actual)) == reinterpret(UInt32,vec(reference))
    @test all(isfinite,actual)
end

@testset "Flint parallel single-token split-K matches the sequential reduction" begin
    rng = Xoshiro(2026121308)
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    for heads in (4,32)
        q = CUDA.cu(randn(rng,Float32,128,heads,1))
        sinks = CUDA.cu(randn(rng,Float32,heads))
        k = CUDA.cu(randn(rng,Float32,128,4,16440))
        v = CUDA.cu(randn(rng,Float32,size(k)))
        @test !ext._flint_parallel_attention(cat(q,q;dims=3),k)
        @test !ext._flint_parallel_attention(q,view(k,:,1:2,:))
        @test !ext._flint_parallel_attention(view(q,1:64,:,:),k)
        for n in (0,1,2,31,32,33,63,64,65,95,96,97,127,128,129,256,513,4097,16384,16385,16411)
            slots = 11:10+n
            flint_single_compare(q,view(k,:,:,slots),view(v,:,:,slots),sinks,17,16+n,0)
        end
        for (first,position,window) in ((40,22,0),(17,149,64),(0,16439,513),(250000,250985,20))
            flint_single_compare(q,k,v,sinks,first,position,window)
        end
        # Exercise strongly separated scores, near ties, and a partial
        # final group whose unused K/V suffix must never be consumed.
        for scale in (0f0,1f-5,100f0)
            first = 29
            last = 211
            kk = copy(view(k,:,:,1:230))
            vv = copy(view(v,:,:,1:230))
            fill!(view(kk,:,:,last-first+2:230),NaN32)
            fill!(view(vv,:,:,last-first+2:230),NaN32)
            flint_single_compare(q .* scale,kk,vv,sinks,first,last,0)
        end
        # Simultaneous requests can select different implementations.
        tasks = [@async Base.ScopedValues.with(() -> ext._flint_parallel_attention(q,k),
            ext._FLINT_PARALLEL_ATTENTION=>enabled) for enabled in (false,true)]
        @test fetch.(tasks) == [false,true]
    end
end

if get(ENV,"LIFEAI_FLINT_256K_ATTENTION_TESTS","false") == "true"
    @testset "Flint multi-tile partitions through 256K" begin
        CUDA.seed!(2026121309)
        q = CUDA.randn(Float32,128,32,1)
        k = CUDA.randn(Float32,128,4,262144)
        v = CUDA.randn(Float32,size(k)...)
        sinks = CUDA.randn(Float32,32)
        for n in (32768,65537,131073,262144)
            flint_single_compare(q,view(k,:,:,1:n),view(v,:,:,1:n),sinks,0,n-1,0)
        end
    end
end
