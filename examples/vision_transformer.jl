# julia --project=. examples/vision_transformer.jl
# Learn horizontal vs. vertical stripes from scratch, with no dataset download.
module ViTExample

using LifeAI: VisionTransformer, vit_features
using Lux
using NNlib: logsoftmax
using Optimisers
using Random: Xoshiro, randn
import Zygote

function stripes(rng, count)
    images = Array{Float32}(undef, 8, 8, 1, count)
    targets = zeros(Float32, 2, count)
    for b in 1:count
        horizontal = isodd(b)
        targets[horizontal ? 1 : 2, b] = 1
        phase = rand(rng, Bool)
        contrast = 0.5f0 + 0.5f0 * rand(rng, Float32)
        for col in 1:8, row in 1:8
            bright = xor(isodd(horizontal ? row : col), phase)
            images[row, col, 1, b] = (bright ? contrast : -contrast) + 0.15f0 * randn(rng, Float32)
        end
    end
    return images, targets
end

function evaluate(model, ps, st, images, targets)
    logits, _ = model(images, ps, Lux.testmode(st))
    loss = -sum(targets .* logsoftmax(logits; dims=1)) / size(images, 4)
    accuracy = count(argmax(logits; dims=1) .== argmax(targets; dims=1)) / size(images, 4)
    return (; loss, accuracy)
end

function main(; steps=30)
    rng = Xoshiro(171)
    train = stripes(rng, 32)
    test = stripes(rng, 32)
    model = VisionTransformer(; image_size=8, patch_size=4, in_channels=1,
        d_model=16, num_heads=2, num_layers=1, num_classes=2)
    ps, st = Lux.setup(rng, model)
    optimizer = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
    before = evaluate(model, ps, st, test...)
    images, targets = train
    for _ in 1:steps
        (_, st), grads = Zygote.withgradient(ps) do params
            logits, next_state = model(images, params, st)
            loss = -sum(targets .* logsoftmax(logits; dims=1)) / size(images, 4)
            return loss, next_state
        end
        optimizer, ps = Optimisers.update(optimizer, ps, only(grads))
    end
    after = evaluate(model, ps, st, test...)
    features, _ = vit_features(model, test[1], ps, Lux.testmode(st))
    println("Held-out stripes before training ", before)
    println("Held-out stripes after $steps updates ", after)
    println("Token tensor ", size(features.tokens), ", pooled features ", size(features.pooled))
    return (; before, after)
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && ViTExample.main()
