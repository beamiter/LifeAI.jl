module Chapter179CLIP

using Test, Lux, Random
using LifeAI: CLIP, clip_encode_image, clip_encode_text, clip_loss
import Zygote, Optimisers

const TINY = (; vocab_size=17, max_length=6, image_size=8, patch_size=4, in_channels=1,
              d_model=8, num_heads=2, num_layers=1, embed_dim=6)

function example()
    rng = Xoshiro(179)
    model = CLIP(; TINY...)
    ps, st = Lux.setup(rng, model)
    images = randn(rng, Float32, 8, 8, 1, 3)
    ids = [1 1 1; 3 4 5; 2 6 7; 17 2 2]
    return model, ps, st, images, ids, ids .!= 17
end

@testset "CLIP input contract" begin
    for bad in ((; vocab_size=0), (; vocab_size=true), (; max_length=-1), (; embed_dim=0),
                (; num_heads=3), (; num_layers=0), (; temperature=false), (; temperature=0),
                (; temperature=Inf), (; temperature=NaN), (; temperature=1e-100),
                (; temperature=1e100), (; vocab_size=typemax(Int)),
                (; max_length=typemax(Int)), (; embed_dim=typemax(Int)))
        @test_throws ArgumentError CLIP(; TINY..., bad...)
    end
    m, ps, st, images, ids, mask = example()
    text(ids, mask) = clip_encode_text(m, ids, mask, ps, st)
    @test_throws ArgumentError m((images, ids), ps, st)
    @test_throws ArgumentError clip_encode_image(m, nothing, ps, st)
    @test_throws ArgumentError clip_encode_image(m, UInt8.(zero(images)), ps, st)
    @test_throws DimensionMismatch clip_encode_image(m, images[1:4, :, :, :], ps, st)
    @test_throws ArgumentError text(ids, Int.(mask))
    @test_throws ArgumentError text(ids, falses(size(mask)))
    @test_throws ArgumentError text(ids, Bool[1 1 1; 0 1 1; 1 1 1; 0 1 1])
    @test_throws ArgumentError text(ids, Bool[1 1 0; 1 1 0; 1 1 0; 1 1 0])
    @test_throws ArgumentError text(ids[1:0, :], mask[1:0, :])
    @test_throws ArgumentError text(ids[:, 1:0], mask[:, 1:0])
    @test_throws ArgumentError text(vec(ids), mask)
    @test_throws ArgumentError text(trues(size(ids)), mask)
    @test_throws ArgumentError text(Float32.(ids), mask)
    @test_throws ArgumentError text(ids .- 1, mask)
    @test_throws ArgumentError text(ids .+ 1, mask)
    @test_throws DimensionMismatch text(ids, mask[:, 1:1])
    @test_throws DimensionMismatch text(ones(Int, 7, 1), trues(7, 1))
end

@testset "CLIP retrieval, causal context and right padding" begin
    model, ps, st, images, ids, mask = example()
    @test Lux.setup(Xoshiro(179), model) == (ps, st)
    @test Lux.parameterlength(model) == Lux.parameterlength(ps) == 2241
    @test only(model.blocks.layers).is_causal
    @test !only(model.vision.blocks.layers).is_causal
    out, next = model((images, ids, mask), ps, st)
    visual, state = clip_encode_image(model, images, ps, st)
    text, state = clip_encode_text(model, Int32.(ids), Array(mask), ps, state)
    @test state == next
    @test visual == out.image_embedding
    @test text.embedding == out.text_embedding
    @test text.tokens == out.tokens
    @test size(out.tokens) == (8, 4, 3)
    @test size(visual) == size(text.embedding) == (6, 3)
    @test vec(sum(abs2, visual; dims=1)) ≈ ones(3)
    @test vec(sum(abs2, text.embedding; dims=1)) ≈ ones(3)
    @test out.logits ≈ visual' * text.embedding ./ 0.07f0
    @test eltype(out.logits) === Float32
    for i in 1:3
        pos = sum(mask[:, i])
        pooled = ps.text_projection.weight * text.tokens[:, pos, i]
        @test text.embedding[:, i] ≈ pooled ./ sqrt(sum(abs2, pooled))
    end
    # A single image may be scored against multiple candidate descriptions.
    one_image, _ = model((images[:, :, :, 2], ids, mask), ps, Lux.testmode(st))
    @test size(one_image.logits) == (1, 3)
    @test one_image.logits ≈ out.logits[2:2, :] atol=1f-4
    @test_throws DimensionMismatch clip_loss(one_image.logits)
    @test all(iszero, text.tokens[:, 4, 1])
    changed = copy(ids)
    changed[4, 1] = 11
    @test first(clip_encode_text(model, changed, mask, ps, st)) == text
    short, _ = clip_encode_text(model, ids[1:3, 1:1], trues(3, 1), ps, st)
    @test short.embedding ≈ text.embedding[:, 1:1] atol=1f-5
    changed[3, 3] = 13
    altered, _ = clip_encode_text(model, changed, mask, ps, st)
    @test altered.tokens[:, 1:2, :] == text.tokens[:, 1:2, :]
    @test altered.embedding[:, 1:2] == text.embedding[:, 1:2]
    @test !isapprox(altered.embedding[:, 3], text.embedding[:, 3])
    # Extremely large logit scales saturate, even when exp(log_scale) would overflow.
    ps.temperature.log_scale .= 1000f0
    hot, _ = model((images, ids, mask), ps, st)
    @test hot.logits ≈ 100f0 .* (visual' * text.embedding)
    ps.image_projection.weight .= 0
    @test all(iszero, first(clip_encode_image(model, images, ps, st)))
end

@testset "Symmetric contrastive objective" begin
    scores = [0.1 -2.0 0.4; 2.0 0.8 0.9; -0.4 0.4 0.9]
    probs = exp.(scores)
    rows = probs ./ sum(probs; dims=2)
    cols = probs ./ sum(probs; dims=1)
    expected = -sum(log(rows[i, i]) + log(cols[i, i]) for i in 1:3) / 6
    @test clip_loss(scores) ≈ expected
    @test clip_loss(permutedims(scores)) ≈ expected
    @test clip_loss(scores .+ 1e6) ≈ expected
    @test clip_loss(zeros(4, 4)) ≈ log(4)
    @test clip_loss(ones(1, 1)) == 0
    @test iszero(clip_loss(Float16[20000 -20000; -20000 20000]))
    @test clip_loss(Float16[-40000 40000; 40000 -40000]) === 80000f0
    @test_throws ArgumentError clip_loss(zeros(0, 0))
    @test_throws ArgumentError clip_loss(ones(Int, 2, 2))
    @test_throws ArgumentError clip_loss(vec(scores))
    @test_throws DimensionMismatch clip_loss(zeros(2, 3))
    expected_grad = (rows + cols) ./ 6
    for i in 1:3
        expected_grad[i, i] -= 1/3
    end
    @test only(Zygote.gradient(clip_loss, scores)) ≈ expected_grad
end

@testset "Contrastive training reaches both towers" begin
    m, ps, st, images, ids, mask = example()
    loss(p) = clip_loss(first(m((images, ids, mask), p, st)).logits)
    initial, gradients = Zygote.withgradient(loss, ps)
    g = only(gradients)
    for grad in (g.vision.patch_projection.weight, g.token_embedding.weight,
                 g.position_embedding.weight, only(g.blocks).attn.q_proj.weight,
                 g.text_projection.weight, g.image_projection.weight, g.temperature.log_scale)
        @test all(isfinite, grad)
        @test any(!iszero, grad)
    end
    @test all(iszero, g.token_embedding.weight[:, 17])
    @test all(iszero, g.position_embedding.weight[:, 5:6])
    opt = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
    for _ in 1:10
        opt, ps = Optimisers.update(opt, ps, g)
        g = only(Zygote.gradient(loss, ps))
    end
    @test loss(ps) < initial
end

end
