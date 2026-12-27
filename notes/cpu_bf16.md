# x86 上的 BF16 存储转换

在 DSW 的 AMD EPYC 上，Julia 1.12.6 将 CPU 识别为 `znver5`。LLVM 18.1.7 以默认 `-O2` 编译 Float32 数组到 BF16 的广播时，可能在选择 `v16bf16 insert_subvector` 指令时失败。

## 复现与定位

`bd969ac` 的 [CI 记录](https://github.com/beamiter/LifeAI.jl/actions/runs/48969838995) 在 60 分钟上限取消。最后打印的测试组是 BF16 存储标签检查。GitHub 日志没有留下编译器栈。

在 DSW 上按相同顺序加载 Flint、Inkling 和量化测试后，旧版 `quantize_flint_parameters` 在构造第一个量化字典时停止前进。Julia 线程栈同时出现 LLVM 的 `CannotYetSelect`、致命错误处理和等待 JIT 编译的 `jl_compile_codeinst_now`。单独编译 `BFloat16.(x)` 的最小程序返回 134，并打印了上述 LLVM 错误。启用和关闭边界检查均可在该 CPU 上触发。关闭 CPU 特性 `avx512bf16` 或使用 `-O1` 后，最小程序均能正常结束。

### Granite Rapids 上的反向转换

[第 205 章的 CI](https://github.com/beamiter/LifeAI.jl/actions/runs/52056589102) 在 Granite Rapids 上也达到 60 分钟上限，最后一个完成的测试组同样是 BF16 存储标签。下一组 Flint 权重量化会把 BF16 矩阵广播转换成 Float32。该次日志缺少编译器栈，因此无法仅凭日志确定超时原因。

在 Julia 1.12.6 与 LLVM 18.1.7 上指定 `graniterapids` 编译目标，用 `precompile` 检查这次转换的代码生成。仅关闭 `avx512bf16` 时出现 `LLVM ERROR: Cannot select: f16 = fp_to_fp16`，退出码 134。额外关闭 `avx512fp16` 后以下检查通过。这是编译目标验证，本地机器为 Zen 4。

```sh
julia -O2 --check-bounds=yes -Cgraniterapids,-avx512bf16,-avx512fp16 -e '
    import Core: BFloat16
    Base.Float32(x::BFloat16) = Base.fpext(Float32, x)
    expand_bf16(x) = Float32.(x)
    @assert precompile(expand_bf16, (Matrix{BFloat16},))
'
```

## 实现与边界

[存储转换](../src/core/bf16_storage.jl)在 x86-64 的 LLVM 18 上用整数位运算完成普通 Float32 数值的最近偶数舍入。次正规数和 NaN 保留当前 CPU 的标量行为。矩阵、切片、转置、伴随和维度置换视图会选择相同的宿主机路径。CUDA 数组、XLA 跟踪数组和其他 LLVM 版本继续使用各自的转换。

这个实现覆盖 safetensors Float32 读入、量化及反量化和 Qwen3 的 CPU RoPE 表准备。构建有长度限制的 RoPE 表时，直接从已有缓存视图转换，省去截取前缀的 Float32 副本。第三方库和其他直接调用 `BFloat16.(x)` 的代码仍可能触发同一编译器问题。

锁定环境的 CI 在 x86-64、LLVM 18 上仅为测试子进程设置 `-Cnative,-avx512bf16,-avx512fp16`，保留原优化级别、依赖锁、全部测试入口与断言。独立的原生 CPU 测试再次启用完整 CPU 特性，直接验证项目的存储转换。设置 `LIFEAI_TEST_PROGRESS=true` 可在进入每个测试文件时记录累计时间和峰值 RSS。

## 验证

原生特性和关闭 `avx512bf16` 两组各测试了 1,507,328 个 Float32 位模式。样本覆盖每个高 16 位、舍入边界、无穷、次正规数、NaN 和随机输入。转换结果与各配置的独立标量结果逐位一致。DSW 原生 `-O2` 专项通过 381 项，另有独立的 10 项原生 CPU 检查。

```sh
julia --startup-file=no -O2 --cpu-target=native --project=. test/support/bf16_native_smoke.jl
julia --startup-file=no -O2 -Cnative,-avx512bf16,-avx512fp16 --project=. -e '
    include("test/test_bf16_storage.jl")
    include("test/test_flint_quantization.jl")
'
```

本轮 DSW 的最小程序、两次诊断栈、命令和回归日志保存在 `/jfs/application/user/bgl/models/lifeai-oracles/ci-locked.PTrrbmnm/`。
