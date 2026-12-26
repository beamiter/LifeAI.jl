# Chapter 174 — DDPM 去噪训练与 DDIM 跳步采样

[Episode 14](README.md) · [系数与参数转换](../../../src/core/sampling.jl) · [训练与采样](../../../src/generation/ddpm.jl) · [Lux 接口](../../../src/generation/diffusion_models.jl) · [测试](../../../test/episodes/episode14_diffusion_models/chapter174_ddpm/test_ddpm.jl)

## 构造和重放训练批次

设时步 `t ∈ 1:T`，用 `ᾱₜ = ∏ᵢ₌₁ᵗ (1 - βᵢ)` 表示累计信号比例。令 `a = √ᾱₜ`、`b = √(1 - ᾱₜ)`。给定干净样本 `x₀` 与标准正态噪声 `ε`，一次运算即可得到 `xₜ = a x₀ + b ε`。批次放在最后一维，图像通常采用 `(高, 宽, 通道, 批次)`。

```julia
using LifeAI, Random

rng = Xoshiro(174)
schedule = linear_diffusion_schedule(1000)
clean = 2f0 .* rand(rng, Float32, 8, 12, 1, 4) .- 1f0
batch = ddpm_training_batch(rng, schedule, clean; prediction_type=:velocity)
replay = ddpm_training_batch(schedule, clean, batch.noise, batch.timesteps;
                             prediction_type=:velocity)
@assert replay == batch
@assert size(batch.noisy) == size(clean)
```

随机版先为每个样本独立均匀抽取一个时步，再用同一随机数发生器生成高斯噪声。显式版可传入一个整数让所有样本共用时步，也可传入长度等于批次大小的整数向量。两种调用都返回 `noisy`、`target`、`timesteps` 和 `noise`。数据张量的形状与浮点类型应一致，即使调度表精度更高，结果也会保持输入类型。

训练、采样和计算权重时应选择相同的预测目标。

| `prediction_type` | 训练目标 | 从模型预测恢复干净样本 |
| --- | --- | --- |
| `:epsilon`（默认） | 噪声 ε | `(xₜ - b ε̂) / a` |
| `:sample` | 干净样本 x₀ | 直接使用预测 |
| `:velocity` | `v = a ε - b x₀` | `a xₜ - b v̂` |

`:epsilon` 和 `:sample` 直接引用对应输入作为目标，训练期间应保持这些数组不变。

## 计算去噪损失

`ddpm_loss` 先对每个样本内的元素计算均方误差，再乘可选的非负逐样本权重。差值和累加至少使用 Float32 精度。`reduction=:none` 返回逐样本向量，`:sum` 对其求和，默认 `:mean` 将和除以批次大小。下面用零预测检查不同信噪比的样本对损失的贡献。

```julia
weights = [diffusion_min_snr_weight(schedule, t; prediction=:velocity)
           for t in batch.timesteps]
prediction = zero(batch.noisy)
errors = ddpm_loss(prediction, batch.target; weights, reduction=:none)
loss = ddpm_loss(prediction, batch.target; weights)
@assert loss ≈ sum(errors) / length(errors)
```

实际训练中可用 `loss, next_state = ddpm_loss(model, batch, ps, st; weights)` 一次完成模型前向计算和损失计算。下一轮训练需要传入返回的 Lux 状态。建议在求梯度前生成批次，让多次计算共享同一组噪声和时步。离散时步和调度表系数固定，梯度可通过加噪、速度目标和均方误差回传。

## 反向采样

`ddpm_step(schedule, noisy, prediction, noise, t)` 用预测的干净样本计算后验均值，再加入标准差为 `√(βₜ (1 - ᾱₜ₋₁) / (1 - ᾱₜ))` 的噪声。这里 `noise` 是本次反向更新独立抽取的标准正态噪声。`t = 1` 时直接返回预测的干净样本，此时可传入 `nothing`。

`ddpm_sample` 从 `T` 到 1 逐步调用 `denoise(x, t::Int)`，只在前 `T - 1` 次更新抽取噪声。`ddim_sample` 使用确定性 DDIM（η = 0），可指定严格递减的时步向量。初始张量应对应首个选中时步，最后一次预测直接给出干净样本，向量中无需添加 0。

两个采样器都会复制初始张量。回调应保持输入不变并返回同形、同类型的预测张量。对 Lux 模型可用 `denoise = diffusion_denoiser(model, ps, st)` 创建推理模式回调。若训练采用速度目标，采样时也要给采样器传入 `prediction_type=:velocity`。

下面用已知的干净样本验证两条采样路径。每一步都根据当前的 `x` 和已知的 `clean` 反推噪声，因此即使 DDPM 的中间状态包含随机扰动，两条路径最后都能恢复原始样本。这项检查只验证采样公式。

```julia
short = linear_diffusion_schedule(8)
initial = ddpm_training_batch(short, clean, batch.noise, 8).noisy
oracle(x, t) = diffusion_epsilon_from_sample(short, x, clean, t)
full = ddpm_sample(Xoshiro(7), short, oracle, initial)
sparse = ddim_sample(short, oracle, initial; timesteps=[8, 5, 2])
@assert full ≈ clean
@assert sparse ≈ clean
```

若训练图像已归一化到 [-1, 1]，可传入 `clip_sample=true` 限制每一步的干净样本估计。DDIM 会据此重新计算噪声。潜变量分布可能超出该范围，默认关闭裁剪。

半精度模型也建议使用 Float32 调度表。过小的 β 或累计信号比例在 Float16 下可能无法表示。还要留意噪声预测误差的放大效应。在 1000 步余弦调度末端，`1 / √ᾱₜ` 约为两万，未经裁剪的估计可能超过 Float16 的表示范围。训练潜变量模型时可考虑使用速度目标，或使用 Float32 张量采样。[训练示例](../../../examples/diffusion.jl)分别演示图像空间的噪声预测和潜变量空间的速度预测。

参考 [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) 和 [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)。
