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
