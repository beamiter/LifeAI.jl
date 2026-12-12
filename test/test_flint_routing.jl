using Test, LifeAI, Random

# Full stable sort is intentionally independent of both router selection paths.
function flint_routing_oracle(logits, k, normalize)
    host = Float32.(Array(logits))
    scores = 1f0 ./ (1f0 .+ exp.(-host))
    ids = Matrix{Int}(undef, k, size(host,2))
    weights = Matrix{Float32}(undef, size(ids))
    for t in axes(host, 2)
        order = sortperm(scores[:,t]; rev=true)[1:k]
        ids[:,t] = order
        chosen = scores[order,t]
        if normalize
            if iszero(sum(chosen))
                raw = host[order,t]
                chosen = exp.(raw .- maximum(raw))
            end
            chosen ./= sum(chosen)
        end
        weights[:,t] = chosen
    end
    return (; expert_ids=ids, weights)
end

@testset "Flint stable small and general top-k routing" begin
    rng = Xoshiro(2026121203)
    for (experts,k) in ((1,1), (4,2), (6,6), (256,6), (16,8), (16,9), (32,32))
        random = randn(rng, Float32, experts, 17)
        tied = round.(random)
        saturated = 100f0 .+ random
        underflow = -1000f0 .+ random
        values = hcat(random, tied, saturated, underflow, zeros(Float32,experts,1))
        for input in (values, Float64.(values), view(values, :, 2:2:size(values,2)),
                values[:,1:0]), normalize in (true, false)
            old = copy(input)
            expected = flint_routing_oracle(input, k, normalize)
            actual = flint_topk_routing(input, k; normalize)
            @test actual.expert_ids == expected.expert_ids
            @test reinterpret(UInt32, actual.weights) == reinterpret(UInt32, expected.weights)
            @test input == old
        end
    end
    for invalid in (Inf32, -Inf32, NaN32)
        x = zeros(Float32, 256, 2)
        x[end,2] = invalid
        @test_throws ArgumentError flint_topk_routing(x, 6)
    end
end
