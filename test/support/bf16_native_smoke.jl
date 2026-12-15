# Run separately with native CPU features, without loading the optional GPU
# compiler stack. A code generation failure here should exit immediately.
using Test
include(joinpath(@__DIR__,"..","..","src","core","bf16_storage.jl"))
Base.@noinline reference_bf16(x::Float32) = BFloat16(x)

@testset "Native CPU BF16 storage" begin
    x = reshape(Float32.(1:8192) ./ 23f0,128,64)
    for input in (x,vec(x),view(x,:,1:63),transpose(x),PermutedDimsArray(x,(2,1)))
        actual = _bf16_storage(input)
        @test eltype(actual) === BFloat16
        @test reinterpret(UInt16,vec(actual)) == reinterpret(UInt16,vec(reference_bf16.(input)))
    end
end

include(joinpath(@__DIR__, "..", "..", "src", "generation", "sampling.jl"))

@testset "Native CPU BF16 logit expansion" begin
    # Cover every finite bit pattern, including signed zeros and subnormals.
    words = filter(word -> word & 0x7f80 != 0x7f80, UInt16.(0:65535))
    logits = collect(reinterpret(BFloat16, words))
    expected = UInt32.(words) .<< 16
    for input in (logits, view(logits, :))
        @test reinterpret(UInt32, _sampling_float32(input)) == expected
        scores, probabilities = _sampling_distribution(input; top_k=1)
        @test count(isfinite, scores) == 1
        @test probabilities[findfirst(==(0x7f7f), words)] == 1
    end
end
