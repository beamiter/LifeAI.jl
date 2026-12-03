# Flint on the DSW workspace

Implementation: `src/io/hf_flint.jl`, `src/data/hf_flint_tokenizer.jl`,
`src/models/flint.jl`, and `src/models/flint_quantized.jl`.
The public API is exported from `src/api.jl`.

The DSW environment already provides Julia and its dependency depot:

```bash
cd /jfs/application/user/bgl/LifeAI.jl
export JULIA_DEPOT_PATH=/jfs/application/user/bgl/envs/lifeai/depot
LIFEAI_JULIA=/jfs/application/user/bgl/envs/lifeai/julia-1.12.6/bin/julia
```

Use `-O1` on this host. The default optimization level stalled in Julia's
`jl_compile_codeinst_now` during validation; the `-O1` native compilation smoke
passed. `--compile=min` works for CPU reference checks but is unsuitable for
CUDA because CUDA requires `llvmcall` compilation. This workaround changes
only the process command, not the shared Julia installation or preferences.

## Flint 1.1 on Blackwell

The pinned official Flint 1.1 NVFP4 checkpoint is available in the DSW model directory below. LifeAI streams the packed weights and published scales directly into CUDA memory. [Pinned official release](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4/tree/cfe46781e18094d2cd010f043dafb67c280e6ff1)

```bash
MODEL_DIR=/jfs/application/user/bgl/models/huggingface/RecursiveSI/flint-v1.1-nvfp4-cfe46781e18094d2cd010f043dafb67c280e6ff1
"$LIFEAI_JULIA" -O1 --project=. scripts/run_flint.jl "$MODEL_DIR" \
  --device cuda --nvfp4-backend native --activation-scaling token \
  --prompt '写一个 Julia 二分查找函数。' --max-new-tokens 128
```

The DSW RTX PRO 5000 72GB run verified all 379 weight shards and loaded 36,734 model tensors, including 36,440 packed NVFP4 projections. Four sampled projections matched independent byte, scale and dequantization checks. Both reference W4A16 and native W4A4 generated text from the official weights. The BF16 checkpoint was checked at the configuration, index and tokenizer level.

A separate Native run with the Julia tool schema produced and parsed a complete `report_result` call with `{"value": "Paris"}` in 30 tokens under a direct system instruction. A different prompt reached its 512-token budget during reasoning.

The verification reports are `flint-v1.1-real.json` and `flint-v1.1-real-tools.json` in `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-lifeai.f9zUvwGN/`.

### Same-GPU comparison with Recursive `rec`

The baseline comparison used the same pinned NVFP4 weights on an RTX PRO 5000 72GB Blackwell, batch 1, with one warmup and three trials per prompt. Each trial used a fresh cache and the same 32 teacher-forced decode tokens. The table reports medians. `rec` used W4A16 with FP8 KV, 2,048-token prefill chunks and an eight-step CUDA graph. LifeAI used native W4A4 with Float32 KV and 4,096-token prefill chunks. [Pinned `rec` engine](https://github.com/recursive-oss/rec/tree/4b33ff6bb6d0e78d601a3548d630507cd9d5d3db/cuda)

| Prompt tokens | LifeAI prefill (ms) | `rec` prefill (ms) | LifeAI decode (tok/s) | `rec` decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,987 | 38 | 37.98 | 382.65 |
| 1,024 | 3,084 | 224 | 30.68 | 380.95 |
| 4,096 | 5,174 | 900 | 29.72 | 375.24 |
| 8,192 | 11,444 | 1,845 | 29.10 | 367.54 |

LifeAI and `rec` chose the same next token in 63 of 132 teacher-forced logit comparisons. The median cosine similarity per prompt ranged from 0.9965 to 0.9994. After loading and preparing the respective engines, the sampled resident GPU memory was 43,416 MiB for LifeAI and 22,668 MiB for `rec`. The full report is `flint-v1.1-comparison.json` under `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-comparison.B1ZULA7k/`.

In a paired LifeAI-only A/B test, sharing multi-token activation quantization across projections reduced median prefill latency by 7.95%, 9.66%, 7.14% and 11.87% at 128, 1,024, 4,096 and 8,192 prompt tokens. All 132 full-vocabulary logit vectors matched bitwise. The A/B trials and GPU regression log are under `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-prefill-reuse.cI6uFJsH/`.

A separate A/B test on top of activation reuse reduced median prefill latency from 4.701 to 4.336 s at 4,096 tokens and from 10.660 to 9.726 s at 8,192 tokens. The MoE route builder groups tokens by expert in one pass while preserving token order within each expert. All 66 full-vocabulary logit vectors matched bitwise. See `moe-routes-ab.json` under `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-route-buckets.g6UTfsUQ/`.

Fusing the routed and shared expert accumulation into one CUDA launch reduced median 32-step decode time from 1.037 to 0.942 s at 128 prompt tokens and from 1.273 to 1.132 s at 4,096 prompt tokens. All 66 full-vocabulary logit vectors matched bitwise. See `decode/decode-merge-ab.json` in the same run directory.

### Combined Flint 1.1 benchmark

Fresh processes ran official `rec`, the original Julia implementation and Julia with all three optimizations on the same GPU and checkpoint. Each shape used one warmup, three timed requests with empty KV caches, and the same 32 forced decode tokens. The two Julia snapshots had identical dependencies and differed in three Flint source files. The timing snapshot used NVIDIA driver 580.126.09, Julia 1.12.6, CUDA.jl 6.2.1, `CUDA_Driver_jll` 13.3.0+1 and the 12.9 runtime preference. [Machine-readable measurements and source hashes](../benchmark_results/flint_1_1_combined/summary.json)

| Prompt tokens | Original / combined / `rec` prefill (ms) | Original / combined / `rec` decode (tok/s) | Combined reduction in total time¹ |
| ---: | ---: | ---: | ---: |
| 128 | 1,995 / 1,838 / 38 | 37.78 / 40.87 / 383.09 | 8.1% |
| 1,024 | 3,000 / 2,694 / 224 | 29.12 / 31.23 / 381.32 | 9.2% |
| 4,096 | 5,103 / 4,403 / 900 | 30.06 / 31.82 / 375.48 | 12.9% |
| 8,192 | 11,373 / 9,643 / 1,843 | 32.16 / 31.75 / 368.19 | 14.2% |

¹ Total time is the median of prefill plus 32 decode steps in each trial. At 8,192 tokens the observed decode rate fell 1.3%, within the spread of the three trial times. Both Julia implementations produced identical bits for all 132 full-vocabulary logit vectors and identical tokens for all seven free greedy generations. Combined Julia and `rec` agreed on 63 of 132 teacher-forced top-1 tokens and two of seven greedy sequences. Prepared process GPU memory was 43,414 MiB for both Julia builds and 22,668 MiB for `rec`. Median post-request memory at 8,192 tokens was 61,524 / 64,564 / 25,660 MiB in table order.

The trace of one warmed decode step after a 128-token prompt captured 3,868 `cuLaunchKernelEx` and 3,003 `cuMemAllocFromPoolAsync` calls. The 47 device-to-host copies of 1,024 bytes match the number of sparse layers and the width of their router logits. The copies occupied 0.017 ms of device time and their correlated host memcpy API calls occupied 0.442 ms. The capture took 88.0 ms with profiling enabled and recorded 18.8 ms of GPU activity after merging overlapping intervals. These counts motivate testing reusable decode buffers and fewer kernel launches. [Single-step profiler](../scripts/profile_flint_decode.jl)

`/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-combined.rGpraQDh/` contains the exact fixture, before/after project snapshots, runtime scripts, raw engine reports, full logits and timing samples. Open `after/decode.trace.json` in Perfetto to inspect CUDA CPU API calls, GPU stream activity and their correlation IDs. `after/decode.trace.json.cpu.txt` contains two Julia CPU stack samples from that step.

To reproduce the Julia benchmark and trace, use the checkpoint revision in the measurements above. Python 3.9+ with `tokenizers==0.22.2` regenerates the measured fixture with SHA-256 `39e5e6e08e52c461d5e6f67364a15a230b70a2026c5a66f83a51c4d5d2ad7688`.

```bash
python3 scripts/flint_benchmark_fixture.py "$MODEL_DIR/tokenizer.json" fixture.json
julia --startup-file=no --threads=1,0 -O1 --project=. scripts/benchmark_flint_1_1.jl "$MODEL_DIR" fixture.json results
julia --startup-file=no --threads=1,0 -O1 --project=. scripts/profile_flint_decode.jl "$MODEL_DIR" fixture.json decode.trace.json
```

## Preparing a quantized checkpoint from floating-point weights

After obtaining the original checkpoint on a filesystem with enough space:

```bash
# The destination must not already exist.
"$LIFEAI_JULIA" -O1 --project=. scripts/quantize_flint.jl \
  /path/to/flint /path/to/flint-int4 int4 128

"$LIFEAI_JULIA" -O1 --project=. scripts/run_flint.jl \
  /path/to/flint-int4 --device cuda --prompt '写一个 Julia 二分查找函数。' \
  --temperature 0 --max-new-tokens 128
```

The Float32 reference and packed INT8/INT4/NVFP4 reference paths share the same Flint equations.
The packed reference reconstructs matrices one projection at a time to reduce
stored-weight memory. Router, embeddings, norms, and attention sinks use
floating point. The estimated stored parameter payload for the official
config is 20.76 GiB for INT4/group128 and 38.12 GiB for INT8, excluding runtime
buffers, allocations and KV cache.

Validation scripts and artifacts:

- `test/flint/test_flint.jl`: independent NumPy logits, cached/full forward,
  sliding-window boundaries, generation, and quantized logits.
- `test/test_flint_io.jl`: checkpoint validation, tokenizer, text decoding.
- `test/test_flint_quantization.jl`: quantization and artifact checksums.
- `scripts/verify_flint_cuda.jl`: float/INT8/INT4 CPU-CUDA parity and generation.
- `benchmark_results/flint/`: DSW run logs and tiny synthetic CLI artifacts.

Fixture weights are synthetic. On 2026-10-28 the complete checkpoint was
downloaded to `/jfs/application/user/bgl/models/RecursiveSI/flint` at revision
`2a247be0c0aec895ccb0ac7ca92229ec6df37288`: all 37 upstream file hashes and
36,734 tensor shapes passed verification. New code, models and logs use the
JuiceFS workspace, including the migrated Julia runtime/depot. The old
`/mnt/public_data/bgl` path is now a compatibility symlink to that workspace.

## NVFP4

The NVFP4 mode uses rowwise 16-element blocks, packed E2M1 data, E4M3FN block
scales and one Float32 dequantization scale per weight tensor. The data uses
nearest-even rounding. Partial final blocks are zero padded and cropped back
to the original input width during inference. Norms, routers, embeddings and
attention sinks retain floating-point weights.

```bash
"$LIFEAI_JULIA" -O1 --project=. scripts/quantize_flint.jl \
  /path/to/flint /path/to/flint-nvfp4 nvfp4
"$LIFEAI_JULIA" -O1 --project=. scripts/run_flint.jl \
  /path/to/flint-nvfp4 --device cuda --temperature 0 --max-new-tokens 128
```

Omitting `group` selects 16 for NVFP4 and retains 128 for INT4/INT8. NVFP4
rejects any group other than 16 and currently supports `calibration=:maxabs`
only. Artifacts written with the new code use format version 2; the reader
still accepts version 1 artifacts. NVFP4 tensors cannot be labeled version 1.

NVFP4 reference inference reconstructs the active projection as Float32.
The native CUDA path prepares packed weights and swizzled scales for cuBLASLt,
quantizes activations, and executes FP4 GEMM with Float32 accumulation/output.
Use `--nvfp4-backend native` for the native path or `reference` for W4A16.
`auto` (the CLI default) chooses native for CUDA NVFP4 weights, reference for CPU.
Native weights retain the portable source plus a GPU preparation cache; call
`flint_native_fp4_stats(bundle)` to inspect added storage and native call count.
The bounded GEMM workspace is shared across weights in one CUDA context.

```bash
"$LIFEAI_JULIA" -O1 --project=. scripts/run_flint.jl \
  /path/to/flint-nvfp4 --device cuda --nvfp4-backend native --prompt '你好'
"$LIFEAI_JULIA" -O1 --project=. scripts/verify_flint_nvfp4_native.jl
"$LIFEAI_JULIA" -O1 --project=. scripts/benchmark_flint_nvfp4_native.jl --quick
"$LIFEAI_JULIA" -O1 --project=. scripts/profile_flint_nvfp4_native.jl
```

Native activation quantization makes this W4A4 arithmetic, unlike reference
W4A16. Batch/chunk boundaries affect the activation global scale. Benchmark
results include quantization/padding overhead and must not be interpreted as
full-model performance. The portable format remains unchanged.

## Resident service and terminal UI

`scripts/run_flint_server.jl` holds one native NVFP4 bundle across requests.
CUDA loading uses `quantize_on_device=true`: BF16 source projections retain
their bits through host reading/upload, then are quantized on the GPU.
`on_progress(name,index,total)` reports loading/preparation progress, and
`generate_flint_tokens(...; on_token=callback)` supports incremental output and
cooperative cancellation when the callback returns `false`.

The loopback worker provides `/healthz` and `/api/chat`. It validates token
budgets, serializes generation, preserves UTF-8 bytes across token boundaries,
and reports native GEMM calls in the final NDJSON packet. Its default limits
are 262144 total context tokens and 512 generated tokens; the DSW deployment
sets `--max-new-tokens 4096`. This includes the
chat template, history and reserved output. Prefill is chunked at 4096 tokens
by default; `phase=prefill` NDJSON events report processed and total tokens.
See [256K context](flint_context256k.md) for memory design and validation.
The service uses `--activation-scaling token`: each token has an independent
GPU activation scale, while GEMMs still use native FP4 inputs and weights.
The standalone CLI supports the same option; its `global` default preserves
the previous arithmetic. `prepare_nvfp4_gemm(...; activation_scaling=:token)`
selects this mode through the Julia API.
The CUDA/native worker warms prefill and decode before publishing readiness;
`--no-warmup` is available for startup diagnostics. Final packets include the
per-request native call delta separately from the cumulative count.
The optimized single-token path keeps activation scaling on-device and batches
GQA attention heads. Final packets separately publish `prompt_eval_duration`,
`decode_duration`, and `lifeai.decode_tokens_per_second`; `eval_duration` retains
its previous total-generation meaning. See [performance analysis](flint_performance.md)
for the measured 1.24 to 18.02 tok/s improvement, validation and remaining gaps.
The v3 path adds shared Q/K/V and expert input quantization, fused normalization,
cached RoPE, persistent CUDA KV storage and device greedy sampling. Its refreshed
baseline measured 19.04 tok/s versus 30.75 tok/s after this round; see the
[v3 analysis](flint_performance_v3.md) for the three-run protocol and numerical limits.

The [Lumen Rust terminal](../tools/tui/README.md) uses `lifeai chat` or `lumen`
and keeps a separate history and draft per model. The old `qwen` command and
Python TUI have been removed. The [router](../tools/console/README.md)
serves Qwen3-8B and Flint through one endpoint. Model switching
waits for the previous worker to exit before starting another GPU process.
The deployed controller is
`/jfs/application/user/bgl/deployments/lifeai_console/control.py`.
