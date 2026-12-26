module Chapter173VectorQuantization

using Test, Lux, Random
using LifeAI: VectorQuantizer, VQAutoencoder, VQVAE, encode, decode, vqvae_loss
import Zygote

@testset "Nearest code assignment and chunk boundaries" begin
    table = Float32[0 2 0; 0 0 2]
    ps = (; codebook=table)
    z = Float32[0.1 2.2 0 1 0; -0.1 0 1.8 0 1]
    for n in (1, 2, 5, 20)
        q = VectorQuantizer(2, 3; chunk_size=n)
        result, _ = q(z, ps, (;))
        @test result.indices == [1, 2, 3, 1, 1] # last two are exact ties
        @test result.quantized == table[:, result.indices] == result.latent
    end
    # Expanding the squared distance as ||e||² - 2eᵀx loses this unit gap.
    close = Float32[10000 10001]
    single = VectorQuantizer(1, 2; chunk_size=1)
    @test first(single(close, (; codebook=close), (;))).indices == [1, 2]
    @test_throws ArgumentError single(close, (; codebook=Float32[NaN 0]), (;))
    @test_throws ArgumentError single(Float32[0 Inf], (; codebook=close), (;))

    rng = Xoshiro(173)
    q = VectorQuantizer(5, 17; chunk_size=7)
    p, s = Lux.setup(rng, q)
    @test Lux.parameterlength(q) == 85
    x = randn(rng, Float32, 3, 4, 5, 2)
    result, _ = q(x, p, s)
    @test size(result.indices) == (3, 4, 2)
    for b in 1:2, row in 1:3, col in 1:4
        distances = [sum(abs2, x[row, col, :, b] .- c) for c in eachcol(p.codebook)]
        i = argmin(distances)
        @test result.indices[row, col, b] == i
        @test result.latent[row, col, :, b] == p.codebook[:, i]
    end
    @test_throws ArgumentError VectorQuantizer(0, 2)
    @test_throws ArgumentError VectorQuantizer(2, true)
    @test_throws ArgumentError VectorQuantizer(2, 8; chunk_size=0)
    @test_throws DimensionMismatch q(z, p, s)
    @test_throws DimensionMismatch q(x, ps, s)
end

@testset "Straight-through and codebook gradients are independent" begin
    q = VectorQuantizer(2, 3)
    table = Float32[0 2 0; 0 0 2]
    z = Float32[0.1 0.2 1.8; 0 0.1 0]
    quantize(x, e) = first(q(x, (; codebook=e), (;)))
    dx, de = Zygote.gradient((x, e) -> sum(quantize(x, e).latent), z, table)
    @test dx == ones(Float32, size(z))
    @test de === nothing || all(iszero, de)

    function terms(x, e)
        selected = quantize(x, e).quantized
        output = (; reconstruction=zero(z), encoded=x, quantized=selected)
        return vqvae_loss(output, zero(z); beta=0.25f0, reduction=:sum)
    end
    result = terms(z, table)
    error = z - table[:, [1, 1, 2]]
    @test result.commitment ≈ result.codebook ≈ sum(abs2, error)
    @test result.loss ≈ 1.25f0 * sum(abs2, error)
    dx, de = Zygote.gradient((x, e) -> terms(x, e).loss, z, table)
    @test dx ≈ 0.5f0 .* error
    @test de[:, 1] ≈ -2 .* (error[:, 1] + error[:, 2])
    @test de[:, 2] ≈ -2 .* error[:, 3]
    @test all(iszero, de[:, 3])
end

@testset "Discrete latent roundtrip and VQ-VAE training" begin
    rng = Xoshiro(174)
    for (input, shape, id_shape) in ((6, (6, 3), (3,)), ((8, 12, 1), (8, 12, 1, 3), (4, 6, 3)))
        model = VQVAE(input, 2, 8; hidden_dims=(4,), chunk_size=5)
        @test model isa VQAutoencoder
        ps, st = Lux.setup(rng, model)
        x = rand(rng, Float32, shape)
        y, _ = model(x, ps, st)
        ids, next = encode(model, x, ps, st)
        @test eltype(ids) === Int
        @test size(ids) == id_shape
        @test ids == y.indices
        @test first(decode(model, ids, ps, next)) == y.reconstruction
        @test size(y.reconstruction) == shape
        terms = vqvae_loss(y, x; reduction=:none)
        @test length(terms.loss) == 3
        @test vqvae_loss(y, x).loss ≈ sum(terms.loss) / 3
        @test terms.codebook == terms.commitment
        @test_throws ArgumentError vqvae_loss(y, x; beta=-0.5)
        @test_throws ArgumentError decode(model, zero(ids), ps, st)
        @test_throws ArgumentError decode(model, fill(9, id_shape), ps, st)
        @test_throws ArgumentError decode(model, trues(id_shape), ps, st)
        @test_throws DimensionMismatch decode(model, ones(Int, 2, 3), ps, st)
        loss(p) = vqvae_loss(first(model(x, p, st)), x; likelihood=:bernoulli).loss
        g = only(Zygote.gradient(loss, ps))
        for grad in (g.quantizer.codebook, last(g.backbone.encoder).weight,
                     last(g.backbone.decoder).weight)
            @test all(isfinite, grad)
            @test any(!iszero, grad)
        end
    end
end

end
