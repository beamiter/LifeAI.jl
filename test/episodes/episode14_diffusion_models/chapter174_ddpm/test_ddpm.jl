module Chapter174DDPM

using Test, Random, Statistics
using LifeAI: DiffusionSchedule, linear_diffusion_schedule, cosine_diffusion_schedule,
    ddpm_training_batch, ddpm_loss, ddpm_step, ddpm_sample, ddim_sample
import Zygote

@testset "Batch-last forward process and prediction parameterizations" begin
    for T in (Float32, Float64)
        rng = Xoshiro(174)
        schedule = DiffusionSchedule(T[0.1, 0.2, 0.3])
        clean = randn(rng, T, 2, 4, 1, 3)
        noise = randn(rng, T, size(clean))
        times = Int32[3, 1, 2]
        cumulative = reshape(T[0.504, 0.9, 0.72], 1, 1, 1, :)
        a, b = sqrt.(cumulative), sqrt.(1 .- cumulative)
        expected = a .* clean .+ b .* noise
        velocity = a .* noise .- b .* clean
        for (kind, target) in ((:epsilon, noise), (:sample, clean), (:velocity, velocity))
            batch = ddpm_training_batch(schedule, clean, noise, times; prediction_type=kind)
            @test eltype(batch.noisy) === eltype(batch.target) === T
            @test batch.timesteps == times && batch.noise == noise
            @test batch.noisy ≈ expected
            @test batch.target ≈ target
            single = ddpm_training_batch(schedule, clean, noise, 2; prediction_type=kind)
            @test single.timesteps === 2
            @test single.noisy ≈ sqrt(T(0.72)) .* clean .+ sqrt(T(0.28)) .* noise
            @test single.target[:,:,:,3] ≈ target[:,:,:,3]
        end

        batch = ddpm_training_batch(Xoshiro(22), schedule, clean; prediction_type=:velocity)
        control = Xoshiro(22)
        @test batch.timesteps == rand(control, 1:3, 3)
        @test batch.noise == randn(control, T, size(clean))
        @test batch == ddpm_training_batch(schedule, clean, batch.noise, batch.timesteps;
                                            prediction_type=:velocity)
    end
    schedule = linear_diffusion_schedule(3; T=Float64)
    vector = Float32[1, 2, 3]
    batch = ddpm_training_batch(schedule, vector, -vector, 1:3; prediction_type=:velocity)
    @test size(batch.noisy) == size(vector)
    @test eltype(batch.noisy) === eltype(batch.target) === Float32
end

@testset "Denoising losses, weighting and gradients" begin
    pred = Float32[1 3; 2 4]
    target = zero(pred)
    weights = [2.0, 0.25]
    @test ddpm_loss(pred, target) === 7.5f0
    @test ddpm_loss(pred, target; reduction=:none) == [2.5, 12.5]
    @test ddpm_loss(pred, target; reduction=:sum) == 15
    @test ddpm_loss(pred, target; weights, reduction=:none) == [5, 3.125]
    @test ddpm_loss(pred, target; weights, reduction=:sum) == 8.125
    @test ddpm_loss(pred, target; weights) === 4.0625f0
    grad = only(Zygote.gradient(x -> ddpm_loss(x, target; weights), pred))
    @test grad ≈ Float32[1 0.375; 2 0.5]

    # Neither the sample size nor the difference fits in Float16 here.
    half = ones(Float16, 256, 256, 1, 2)
    @test ddpm_loss(half, zero(half)) === 1f0
    @test ddpm_loss(half, zero(half); reduction=:none) == Float32[1, 1]
    @test ddpm_loss(Float16[40000], Float16[-40000]) === abs2(80000f0)

    schedule = DiffusionSchedule([0.25, 0.5])
    clean, noise = Float64.(pred), ones(2, 2)
    dx, de = Zygote.gradient(clean, noise) do x, e
        batch = ddpm_training_batch(schedule, x, e, [1, 2]; prediction_type=:velocity)
        sum(batch.noisy) + 2sum(batch.target)
    end
    a, b = sqrt.([0.75 0.375]), sqrt.([0.25 0.625])
    @test dx ≈ repeat(a .- 2b, 2)
    @test de ≈ repeat(b .+ 2a, 2)
end

@testset "Fixed-variance posterior and clean endpoint" begin
    schedule = DiffusionSchedule([0.1, 0.2, 0.3])
    clean = [2.0 -0.75; -3.0 0.25]
    epsilon = [0.4 0.5; -0.1 0.3]
    z = [-1.0 1.0; -0.5 0.5]
    noisy = sqrt(0.72) .* clean .+ sqrt(0.28) .* epsilon
    velocity = sqrt(0.72) .* epsilon .- sqrt(0.28) .* clean
    # For t = 2, alpha_bar[1] = 0.9, alpha_bar[2] = 0.72.
    posterior = x -> (0.2sqrt(0.9) .* x .+ 0.1sqrt(0.8) .* noisy) ./ 0.28 .+
        sqrt(0.2 * 0.1 / 0.28) .* z
    for (kind, prediction) in ((:epsilon, epsilon), (:velocity, velocity), (:sample, clean))
        @test ddpm_step(schedule, noisy, prediction, z, 2;
                        prediction_type=kind) ≈ posterior(clean)
        @test ddpm_step(schedule, noisy, prediction, z, 2;
                        prediction_type=kind, clip_sample=true) ≈ posterior(clamp.(clean, -1, 1))
        first = ddpm_training_batch(schedule, clean, epsilon, 1; prediction_type=kind)
        @test ddpm_step(schedule, first.noisy, first.target, nothing, 1;
                        prediction_type=kind) ≈ clean
        @test ddpm_step(schedule, first.noisy, first.target, z, 1;
                        prediction_type=kind) ≈ clean
    end
    # Floating-point beta / (1 - alpha) may differ from one at the endpoint.
    @test ddpm_step(linear_diffusion_schedule(2), noisy, clean, z, 1;
                    prediction_type=:sample) == clean
end

@testset "DDPM reproducibility, callback order and RNG consumption" begin
    schedule = cosine_diffusion_schedule(5; T=Float64)
    initial = randn(Xoshiro(174), Float32, 2, 2, 1, 2)
    original = copy(initial)
    seen = Int[]
    model = (x, t) -> x .* (0.1f0 * t)
    rng, reference = Xoshiro(9), Xoshiro(9)
    denoise = function (x, t::Int)
        push!(seen, t)
        @test eltype(x) === Float32
        @test x !== initial
        return model(x, t)
    end
    actual = ddpm_sample(rng, schedule, denoise, initial; prediction_type=:velocity)
    expected = initial
    for t in 5:-1:1
        z = t == 1 ? nothing : randn(reference, Float32, size(initial))
        expected = ddpm_step(schedule, expected, model(expected, t), z, t;
                             prediction_type=:velocity)
    end
    @test actual == expected
    @test rand(rng) == rand(reference)
    @test seen == collect(5:-1:1)
    @test initial == original
    @test actual == ddpm_sample(Xoshiro(9), schedule, model, initial; prediction_type=:velocity)
    @test actual != ddpm_sample(Xoshiro(10), schedule, model, initial; prediction_type=:velocity)

    rng = Xoshiro(10)
    result = ddpm_sample(rng, DiffusionSchedule([0.05]), (x, t) -> x, initial;
                         prediction_type=:sample)
    @test result == original && result !== initial
    @test rand(rng) == rand(Xoshiro(10))
end

@testset "Deterministic DDIM, sparse schedules and clipping" begin
    schedule = DiffusionSchedule([0.1, 0.2, 0.3, 0.4])
    clean = [-0.5 0.7; 1.3 -2.0]
    epsilon = [0.1 0.2; -0.5 0.3]
    for kind in (:epsilon, :sample, :velocity), steps in (4:-1:1, [4, 2], [3])
        seen = Int[]
        forward(t) = ddpm_training_batch(schedule, clean, epsilon, t; prediction_type=kind)
        denoise = function (x, t::Int)
            push!(seen, t)
            @test x ≈ forward(t).noisy
            return forward(t).target
        end
        initial = forward(first(steps)).noisy
        result = ddim_sample(schedule, denoise, initial; timesteps=steps, prediction_type=kind)
        @test result ≈ clean
        @test seen == collect(steps)
    end
    initial = ddpm_training_batch(schedule, clean, epsilon, 4).noisy
    @test ddim_sample(schedule, (x, t) -> epsilon, initial) ≈ clean
    clipped = clamp.(clean, -1, 1)
    corrected = (initial .- sqrt(0.3024) .* clipped) ./ sqrt(1 - 0.3024)
    intermediate = sqrt(0.72) .* clipped .+ sqrt(0.28) .* corrected
    denoise = function (x, t)
        t == 2 && @test x ≈ intermediate
        return t == 4 ? epsilon : corrected
    end
    @test ddim_sample(schedule, denoise, initial; timesteps=[4, 2], clip_sample=true) ≈ clipped

    # A very small terminal signal makes the unclipped estimate exceed Float16.
    tiny = cosine_diffusion_schedule(1000)
    half = Float16[4, -4]
    estimate = (x, t) -> zero(x)
    @test ddim_sample(tiny, estimate, half; timesteps=[1000], clip_sample=true) ==
        Float16[1, -1]
    last = ddpm_step(tiny, half, zero(half), zero(half), 1000; clip_sample=true)
    @test eltype(last) === Float16 && all(isfinite, last)
end

@testset "Malformed tensors, schedules and sampling callbacks" begin
    schedule = linear_diffusion_schedule(3)
    x = ones(Float32, 2, 3)
    @test_throws ArgumentError ddpm_training_batch(schedule, x, x, true)
    @test_throws ArgumentError ddpm_training_batch(schedule, x, x, [1.0, 2.0, 3.0])
    @test_throws ArgumentError ddpm_training_batch(schedule, x, x, 2; prediction_type=:unknown)
    @test_throws ArgumentError ddpm_training_batch(schedule, x, Float64.(x), 2)
    @test_throws ArgumentError ddpm_training_batch(schedule, zeros(2, 0), zeros(2, 0), 2)
    @test_throws BoundsError ddpm_training_batch(schedule, x, x, [3, 0, 1])
    @test_throws DimensionMismatch ddpm_training_batch(schedule, x, x, [1])
    @test_throws DimensionMismatch ddpm_training_batch(schedule, x, zeros(Float32, 2), 2)
    @test_throws DimensionMismatch ddpm_loss(x, vec(x))
    @test_throws DimensionMismatch ddpm_loss(x, x; weights=[1, 2])
    @test_throws ArgumentError ddpm_loss(x, x; reduction=:bad)
    for bad in ([1, -2, 3], [1, Inf, 1], [1, NaN, 2], [1, 1e100, 2], trues(3))
        @test_throws ArgumentError ddpm_loss(x, x; weights=bad)
    end
    @test_throws ArgumentError ddpm_step(schedule, x, x, nothing, 2)
    @test_throws BoundsError ddpm_step(schedule, x, x, x, 4)
    @test_throws DimensionMismatch ddpm_step(schedule, x, x, vec(x), 2)
    @test_throws DimensionMismatch ddpm_sample(Xoshiro(1), schedule, (x, t) -> vec(x), x)
    @test_throws ArgumentError ddim_sample(schedule, (x, t) -> Float64.(x), x)
    fail = (x, t) -> error("invalid arguments must fail before denoising")
    for bad in (Int[], [2, 2], [1, 3], [true], [3.0, 1.0])
        @test_throws ArgumentError ddim_sample(schedule, fail, x; timesteps=bad)
    end
    @test_throws BoundsError ddim_sample(schedule, fail, x; timesteps=[3, 0])
    schedule.alphas[1] = NaN32
    rng = Xoshiro(174)
    @test_throws ArgumentError ddpm_training_batch(rng, schedule, x)
    @test_throws ArgumentError ddpm_sample(rng, schedule, fail, x)
    @test_throws ArgumentError ddim_sample(schedule, fail, x; timesteps=[3])
    @test rand(rng) == rand(Xoshiro(174))
end

end
