using Random: Xoshiro
import Lux, Zygote

@testset "TGI policy history and normalization" begin
    rng = Xoshiro(13)
    policy = Policy()
    ps, st = Lux.setup(rng, policy)
    @test size(ps.layer_1.weight) == (512, 597)
    @test maximum(abs, ps.layer_4.weight) <= 0.01f0 / sqrt(128f0)
    @test iszero(ps.layer_4.bias)
    @test size(first(policy((zeros(Float32, 99, 2, 5), zeros(Float32, 102, 2)), ps, st))) == (29, 2)
    @test size(Lux.initialparameters(rng, Policy(hist=1)).layer_1.weight) == (512, 201)

    small = Policy(obs_dim=2, hist=2, extra_dim=1, hidden=())
    p, s = Lux.setup(rng, small)
    p.layer_1.weight .= 0f0
    p.layer_1.weight[1, :] .= (1f0, 10f0, 100f0, 1000f0, 10000f0)
    history = cat(Float32[1 5; 2 6], Float32[3 7; 4 8]; dims=3)
    extra = Float32[9 10; 20 30]
    values, same = small((history, extra), p, s)
    @test values[1, :] ≈ Float32[94321, 108765] ./ sqrt(1.0001f0)
    @test same.obs_norm.count == 0f0
    before = advance_history(history, Float32[15 20; 17 21])
    @test before[:, :, 1] == history[:, :, 2]
    @test before[:, :, 2] == Float32[15 20; 17 21]
    @test history[:, :, 1] == Float32[1 5; 2 6]
    @test_throws DimensionMismatch small((history[:, :, 1:1], extra), p, s)

    stats = update_norms(small, (history, extra), s)
    stats = update_norms(small, (Float32[9; 10;;], Float32[11;;]), stats)
    @test stats.obs_norm.count == 5f0
    @test stats.obs_norm.mean ≈ Float32[5, 6]
    @test stats.obs_norm.var ≈ Float32[8, 8]
    @test stats.extra_norm.count == 3f0
    @test stats.extra_norm.mean ≈ Float32[10]
    @test stats.extra_norm.var ≈ Float32[2/3]
    @test s.obs_norm.count == 0f0

    g = only(Zygote.gradient(h -> sum(first(small((h, extra), p, stats))), history))
    @test g[:, 1, 2] ≈ Float32[100, 1000] ./ sqrt(8.0001f0)
    gp = only(Zygote.gradient(q -> sum(first(small((history, extra), q, stats))), p))
    @test gp.layer_1.weight[29, 5] ≈ -inv(sqrt(2f0 / 3f0 + 0.0001f0))
end

@testset "TGI critic values and gradients" begin
    critic = Critic(2; hidden=())
    ps, st = Lux.setup(Xoshiro(3), critic)
    ps.layer_1.weight .= Float32[2 -3]
    ps.layer_1.bias .= 0.5f0
    x = Float32[1 3; 2 6]
    fitted = update_norms(critic, x, st)
    val, same = critic(x, ps, fitted)
    @test val ≈ Float32[0.5 - 2 / sqrt(1.0001) + 6 / sqrt(4.0001),
        0.5 + 2 / sqrt(1.0001) - 6 / sqrt(4.0001)]
    @test same.norm.count == 2f0
    @test st.norm.count == 0f0
    gx = only(Zygote.gradient(x -> sum(first(critic(x, ps, fitted))), x))
    @test gx[:, 1] ≈ Float32[2 / sqrt(1.0001), -3 / sqrt(4.0001)]
    @test only(Zygote.gradient(p -> sum(first(critic(x, p, fitted))), ps)).layer_1.bias == Float32[2]
    @test size(Lux.initialparameters(Xoshiro(3), Critic()).layer_1.weight) == (512, 198)
end
