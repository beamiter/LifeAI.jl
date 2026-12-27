# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter205SingleTokenTop
using Test
import LifeAI

@testset "Signed zero and stable ties in single-token selection" begin
    # A synthetic zero offset isolates the total ordering of signed zeros.
    ctx = (; values=[-0.0, 0.0], peak=0.0, logmass=0.0)
    paths = [[mod1(i, 2)] for i in 1:257]
    scores = [ctx.values[only(ids)] for ids in paths]
    order = sortperm(scores; rev=true)
    for k in (1, 2, 16, 17, 64, 128, 129, length(paths))
        actual = LifeAI._hf_top_single_tokens(paths, ctx, k)
        @test isequal(actual, [(scores[i], -i) for i in order[1:k]])
    end
end

@testset "Single-token scratch under repeated replacement" begin
    n = 65_536
    paths = [[i] for i in 1:n]
    ctx = LifeAI._hf_logprob_context(collect(1.0:n))
    for k in (2, 16, 17, 64)
        best = LifeAI._hf_top_single_tokens(paths, ctx, k)
        @test last.(best) == collect(-n:(-n + k - 1))
        bytes = @allocated LifeAI._hf_top_single_tokens(paths, ctx, k)
        @test bytes < n * sizeof(Float64) ÷ 8
    end
end
end
