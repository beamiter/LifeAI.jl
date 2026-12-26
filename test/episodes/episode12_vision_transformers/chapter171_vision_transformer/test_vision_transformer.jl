module Chapter171VisionTransformer

using Test, Random, Lux
using NNlib: gelu, softmax, logsoftmax
using Statistics: mean
using LifeAI: VisionTransformer, vit_patchify, vit_features
import LifeAI
import Zygote
import Optimisers

const TINY = (; image_size=(4, 9), patch_size=(2, 3), in_channels=2,
              d_model=8, num_heads=2, num_layers=1, num_classes=3, mlp_ratio=2)

# An explicit scalar loop defines the order independently of reshape/permutedims.
function reference_patches(x, (ph, pw))
    h, w, c, b = size(x)
    patches = similar(x, ph * pw * c, (h ÷ ph) * (w ÷ pw), b)
    for n in 1:b, r in 0:(h ÷ ph - 1), s in 0:(w ÷ pw - 1)
        for k in 1:c, i in 1:ph, j in 1:pw
            offset = ((k - 1) * ph + i - 1) * pw + j
            patches[offset, r * (w ÷ pw) + s + 1, n] = x[r * ph + i, s * pw + j, k, n]
        end
    end
    return patches
end

# One image, one block. Compute each attention head with ordinary matrices.
function reference_encoder(patches, ps, heads)
    linear(p, x) = p.weight * x .+ vec(p.bias)
    function norm(p, x)
        z = x .- mean(x; dims=1)
        z = z ./ sqrt.(mean(abs2, z; dims=1) .+ 1f-6)
        return z .* vec(p.scale) .+ vec(p.bias)
    end
    x = hcat(vec(ps.embeddings.cls_token), linear(ps.patch_projection, patches)) .+
        ps.embeddings.position
    block = only(ps.blocks)
    a = block.attn
    q, k, v = map(p -> linear(p, norm(block.norm1, x)), (a.q_proj, a.k_proj, a.v_proj))
    d = size(x, 1) ÷ heads
    context = map(1:heads) do head
        rows = (head - 1) * d .+ (1:d)
        weights = softmax(k[rows, :]' * q[rows, :] ./ sqrt(Float32(d)); dims=1)
        v[rows, :] * weights
    end
    x = x + linear(a.o_proj, vcat(context...))
    up, down = block.mlp
    x = x + linear(down, gelu.(linear(up, norm(block.norm2, x))))
    tokens = norm(ps.final_norm, x)
    return tokens, linear(ps.head, tokens[:, 1])
end

@testset "ViT patch order and input contracts" begin
    images = reshape(1:216, 4, 9, 2, 3)
    expected = reference_patches(images, (2, 3))
    @test vit_patchify(images, (2, 3)) == expected
    @test vit_patchify(images[:, :, :, 2], (2, 3)) == expected[:, :, 2:2]
    @test vit_patchify(reshape(1:16, 4, 4, 1), 2)[:, :, 1] ==
        [1 9 3 11; 5 13 7 15; 2 10 4 12; 6 14 8 16]
    @test_throws DimensionMismatch vit_patchify(images, 2)
    @test_throws DimensionMismatch vit_patchify(zeros(4, 4), 2)
    @test_throws ArgumentError vit_patchify(zeros(4, 4, 3, 0), 2)

    @test Lux.parameterlength(VisionTransformer()) == 86_567_656
    for invalid in ((; image_size=true), (; patch_size=(0, 3)), (; patch_size=(2,)),
                    (; image_size=(4, 9, 1)), (; num_layers=0), (; num_heads=3),
                    (; in_channels=-2), (; num_classes=0), (; d_model=0),
                    (; mlp_ratio=NaN), (; pool=:all), (; norm_epsilon=Inf),
                    (; embedding_dropout=1), (; embedding_dropout=-0.1),
                    (; num_layers=typemax(Int)), (; num_classes=typemax(Int)))
        @test_throws ArgumentError VisionTransformer(; TINY..., invalid...)
    end
    @test_throws DimensionMismatch VisionTransformer(; TINY..., patch_size=2)
    m = VisionTransformer(; TINY...)
    ps, st = Lux.setup(Xoshiro(1), m)
    @test_throws ArgumentError m(images, ps, st)
    @test_throws DimensionMismatch m(zeros(Float32, 4, 9, 3), ps, st)
    @test_throws DimensionMismatch m(zeros(Float32, 6, 6, 2), ps, st)
end

@testset "ViT independent pre-norm, full attention and classifier" begin
    rng = Xoshiro(171)
    m = VisionTransformer(; TINY...)
    ps, st = Lux.setup(rng, m)
    @test Lux.parameterlength(m) == Lux.parameterlength(ps)
    @test Lux.setup(Xoshiro(171), m) == (ps, st)
    @test !only(m.blocks.layers).is_causal
    x = randn(rng, Float32, 4, 9, 2, 3)
    y, st1 = m(x, ps, st)
    features, st2 = vit_features(m, x, ps, st)
    @test st1 == st2 == st
    @test features.grid_size == (2, 3)
    @test size(features.tokens) == (8, 7, 3)
    @test features.pooled == features.tokens[:, 1, :]
    @test size(y) == (3, 3)
    patches = reference_patches(x, (2, 3))
    for b in axes(x, 4)
        tokens, expected = reference_encoder(patches[:, :, b], ps, m.num_heads)
        @test features.tokens[:, :, b] ≈ tokens atol=3f-5
        @test y[:, b] ≈ expected atol=3f-5
        single, _ = m(x[:, :, :, b], ps, st)
        @test size(single) == (3, 1)
        @test single ≈ y[:, b:b] atol=3f-5
    end
    # A causal mask would prevent CLS from seeing the last patch.
    altered = copy(x)
    altered[4, 9, 2, 1] += 5
    changed, _ = m(altered, ps, st)
    @test !isapprox(changed[:, 1], y[:, 1])
    @test changed[:, 2:end] == y[:, 2:end]
end

@testset "ViT encoder, dropout state and two-dimensional positions" begin
    rng = Xoshiro(172)
    m = VisionTransformer(; TINY..., num_layers=2, num_classes=nothing, pool=:mean,
        interpolate_positions=true, embedding_dropout=0.25)
    ps, st = Lux.setup(rng, m)
    @test isempty(ps.head)
    @test ps.blocks.layer_1.attn.q_proj.weight != ps.blocks.layer_2.attn.q_proj.weight
    img = randn(rng, Float32, 6, 6, 2, 2)
    # Exercise training-mode dropout in the same AD context as a training step.
    (y1, next), _ = Zygote.pullback(p -> m(img, p, st), ps)
    (y2, _), _ = Zygote.pullback(p -> m(img, p, next), ps)
    @test y1 != y2
    inference = Lux.testmode(st)
    features, _ = vit_features(m, img, ps, inference)
    y, _ = m(img, ps, inference)
    @test features.grid_size == (3, 2)
    @test size(y) == (8, 2)
    @test y == features.pooled
    @test y ≈ dropdims(mean(features.tokens[:, 2:end, :]; dims=2); dims=2)
    @test first(m(img, ps, inference)) == y
    @test size(first(m(zeros(Float32, 2, 3, 2), ps, inference))) == (8, 1)
    @test_throws DimensionMismatch m(zeros(Float32, 7, 6, 2), ps, inference)

    # A 2×2 spatial ramp has known bilinear values at every 3×3 grid point.
    pos = Float32[-10 0 2 4 6]
    @test LifeAI._vit_positions(pos, (2, 2), (2, 2)) === pos
    @test LifeAI._vit_positions(pos, (2, 2), (3, 3)) ≈
        Float32[-10 0 1 2 2 3 4 4 5 6]
    @test LifeAI._vit_positions(pos, (2, 2), (1, 4)) ≈
        Float32[-10 2 2.5 3.5 4]
end

@testset "ViT end-to-end gradients through resized positions" begin
    rng = Xoshiro(173)
    model = VisionTransformer(; TINY..., interpolate_positions=true)
    ps, st = Lux.setup(rng, model)
    images = randn(rng, Float32, 6, 12, 2, 2)
    function loss(x, p)
        logits = first(model(x, p, st))
        logp = logsoftmax(logits; dims=1)
        return -(logp[1, 1] + logp[3, 2]) / 2
    end
    dx, dp = Zygote.gradient(loss, images, ps)
    for grad in (dx, dp.patch_projection.weight, dp.embeddings.cls_token,
                 dp.embeddings.position[:, 2:end], only(dp.blocks).attn.q_proj.weight,
                 only(dp.blocks).mlp.layer_1.weight, dp.final_norm.scale, dp.head.weight)
        @test all(isfinite, grad)
        @test any(!iszero, grad)
    end
    # Compare the strongest pixel derivative to a centered difference.
    index = argmax(abs.(dx))
    delta = zeros(Float32, size(images))
    delta[index] = 0.002f0
    numerical = (loss(images + delta, ps) - loss(images - delta, ps)) / (2 * delta[index])
    @test isapprox(dx[index], numerical; rtol=0.02, atol=5f-4)
    opt = Optimisers.setup(Optimisers.Descent(1f-4), ps)
    _, trained = Optimisers.update(opt, ps, dp)
    @test loss(images, trained) < loss(images, ps)
end

end # module Chapter171VisionTransformer
