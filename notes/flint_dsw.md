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

### Flint 1.1 single-token expert decode

On 2026-12-12, the DSW RTX PRO 5000 72GB ran commit `47a3b45` and then the optimized version in separate processes. Each used the pinned Flint 1.1 weights, native W4A4 with token scaling, Float32 KV, batch size one and the same fixture as the combined benchmark. All 132 full-vocabulary Float32 vectors matched bit for bit, and all seven greedy generations had identical token IDs. [Timing samples, hashes and trace counts](../benchmark_results/flint_1_1_decode/summary.json)

| Prompt tokens | Decode before → after (tokens/s) | Throughput change | Prefill before → after (ms) | Prefill + 32 steps before → after (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 28.22 → 50.38 | +78.5% | 2,030 → 1,866 | 3,164 → 2,565 |
| 1,024 | 30.83 → 41.99 | +36.2% | 3,062 → 3,262 | 4,081 → 4,019 |
| 4,096 | 27.21 → 40.17 | +47.6% | 5,734 → 5,765 | 6,769 → 6,562 |
| 8,192 | 29.48 → 39.28 | +33.2% | 11,422 → 11,949 | 12,507 → 12,867 |

Each shape used one warmup and three fresh-cache trials. Each column uses its own median. Total times come from adding both phases within each trial. The shared host had variable CPU load, so the percentages describe these runs. At 8,192 tokens, longer prefill outweighed the decode gain and median total time rose 2.9%. Both processes used 43,414 MiB of GPU memory after preparation.

At forced step five after 128 prompt tokens, CUPTI recorded 3,003 → 1,358 `cuMemAllocFromPoolAsync` calls (−54.8%) and 3,868 → 2,599 `cuLaunchKernelEx` calls (−32.8%). The device trace lost 658 broadcast launches, 329 maximum reductions and 329 pack launches, and gained 47 fused launches. Profiling ran after timing. Both benchmark runs made 1,894,620 native GEMM calls.

The native CUDA path now reuses gate, up and down projection buffers for the selected experts. Each sparse layer launches one CUDA block per expert in a single kernel. Each block computes SiLU times up, reduces its own activation maximum and packs the down-projection input with the existing NVFP4 rounding rules. The six routed experts and the wider shared expert each have independent scales. The final weighted merge still produces a fresh matrix.

The workspace belongs to the CUDA context and retains only the most recent group shape. The cuBLASLt lock covers submission through the merge, and a stream change waits for the previous stream. Expert IDs and weights can change without replacing the workspace. The public GEMM calls still return independent arrays. Multi-token prefill keeps its previous path.

The DSW archive at `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-decode.CfOaxL0T/` contains both source snapshots, SHA-256 manifests, the input fixture, full logits, traces, run scripts and logs. The processes used Julia 1.12.6 with `--startup-file=no --compiled-modules=existing --heap-size-hint=1200M -O1 --threads=1,0`, CUDA.jl 6.2.1, CUDA_Driver_jll 13.3.1+0 and the CUDA 12.9 runtime preference.

To reproduce the comparison, use these flags in the benchmark above in each checkout with the same fixture. Write the reports and full logits to separate `before` and `after` directories. For launch and allocation counts, put a matching `decode.trace.json` from the profiler in each directory. The comparison checks the checkpoint revision, fixture digest, logit file sizes and hashes, and greedy outputs before reporting timings.

```bash
python3 scripts/compare_flint_decode.py fixture.json before after > summary.json
julia --startup-file=no -O1 --project=. test/test_flint_decode_kernels.jl
julia --startup-file=no -O1 --project=. test/test_flint_decode_experts.jl
```

After timing, the Ripple offload regression exposed a shared artifact issue. Julia 1.12 could write `Core.BFloat16` when the caller had no `BFloat16` binding. The Flint and Ripple writer now emits `BFloat16` consistently and the reader accepts both spellings without loosening storage or checksum checks. This serialization fix is outside the benchmark snapshots. The rerun passed all 34,534 checks in the targeted CUDA suite, including all 17 Ripple native checks. See `regress.sh` and `regress.log` in the archive.

### Flint 1.1 routed expert prefill

On 2026-12-12, the DSW RTX PRO 5000 72GB ran the reference and optimized paths on the same resident Flint 1.1 NVFP4 checkpoint with token scaling, Float32 KV and 4,096-token chunks. Both produced identical bits for all 132 full-vocabulary logit vectors, also matching the earlier decode archive. All seven free greedy sequences matched. [Trials, hashes and CUPTI counts](../benchmark_results/flint_1_1_prefill/summary.json)

| Prompt tokens | Median prefill before → after (ms) | Prefill reduction | Median prefill + 32 steps before → after (ms) | Total reduction |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2,111 → 381 | 81.9% | 2,856 → 1,128 | 60.5% |
| 1,024 | 3,168 → 699 | 77.9% | 3,901 → 1,440 | 63.1% |
| 4,096 | 5,310 → 2,570 | 51.6% | 6,149 → 3,315 | 46.1% |
| 8,192 | 12,599 → 5,887 | 53.3% | 13,424 → 6,612 | 50.7% |

Total time is the median of the within-trial sums. Decode code was unchanged. At 8,192 tokens the median decode time rose from 0.826 to 0.861 seconds, with one 1.607-second sample. These are measurements from three trials on a shared host.

For a separate 4,096-token first-sparse-layer check, median time across seven unprofiled trials fell from 82.20 to 26.28 ms. A warmed CUPTI capture for that layer recorded 5,642 → 30 pool allocations, 1,539 → 6 stream synchronizations, 5,130 → 1,551 kernel launches and 1,026 → 3 host-to-device copies. Both traces contain 771 FP4 GEMM kernels. These counts cover one layer with synthetic activations. The table above uses full model requests.

The raw reports, logits, layer traces, source snapshots and launch scripts are in `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-prefill.IDI2nD5J/`. The earlier separate-process baseline stopped under memory pressure. Its partial results are archived under `diagnostics/` and excluded from the paired measurements.

For a multi-token chunk, each sparse layer quantizes its normalized input once for all routed experts. A single upload supplies the token indices and weights in expert order. Each expert gathers packed values and swizzled scales, runs its gate and up projections, then computes SiLU times up and packs the down-projection input in one kernel. A final kernel scatters the weighted output. It rounds each product before adding it, in the same expert order as the reference path.

The temporary projection buffers hold the largest active bucket and are reused on one stream within the layer. A one-token bucket keeps device alpha and beta, matching the native one-token GEMM. The fast path requires CUDA Float32 activations, native NVFP4 weights with token scaling and uniform routed expert widths. Mixed weights, global scaling and projection output widths needing padding keep the reference path. Shared experts and single-token decode use their existing paths.

Run the paired benchmark in a dedicated process with the checkpoint and fixture above. The process switches only the routed prefill implementation. Each shape gets one warmup per mode and three measured requests per mode, alternating which runs first. Requests start with empty KV caches. The layer profiler runs separately after all timing and generation checks. It uses the first sparse layer of the real checkpoint with a seeded synthetic input of 4,096 tokens.

```bash
"$LIFEAI_JULIA" --startup-file=no --compiled-modules=existing --heap-size-hint=1200M -O1 \
  --threads=1,0 --project=. scripts/benchmark_flint_prefill.jl "$MODEL_DIR" fixture.json paired
python3 scripts/compare_flint_decode.py fixture.json paired/before paired/after > paired/summary.json
"$LIFEAI_JULIA" --startup-file=no -O1 --project=. test/test_flint_prefill_experts.jl
```

### Flint 1.1 stable top-k routing

For up to eight selected experts, the host scans each column in increasing expert order, computes Float32 sigmoid scores and inserts each candidate after existing ties. This avoids the full score matrix and a separate permutation per token. Normalization uses the same selected-score sum and falls back to shifted exponentials when every selected score underflows to zero. Larger selections retain partial sorting. The [routing tests](../test/test_flint_routing.jl) use an independent stable full sort, including saturated scores and ties at the cutoff.

On the DSW CPU, 11 pairs of measurements on the same synthetic 256 × 4,096 Float32 input with six selected experts gave medians of 15.970 → 9.141 ms per call. Host allocations fell from 22,415,872 to 4,489,560 bytes. The CPU measurement excludes GPU transfers.

A separate same-process comparison switched only the routing implementation. Both modes used packed expert prefill. The two comparisons started under different host loads, so use the baseline in each table. All 132 logit vectors matched both the old router and the prior prefill report bit for bit. All seven greedy sequences matched. [Router measurements](../benchmark_results/flint_1_1_prefill/router.json)

| Prompt tokens | Median prefill before → after (ms) | Median prefill + 32 steps before → after (ms) |
| ---: | ---: | ---: |
| 128 | 383 → 368 | 1,112 → 1,079 |
| 1,024 | 765 → 626 | 1,512 → 1,888 |
| 4,096 | 2,701 → 1,548 | 3,568 → 2,358 |
| 8,192 | 6,686 → 4,197 | 7,453 → 4,879 |

The three-trial 1,024-token result includes a 24.9% increase in median total time. Optimized decode samples ranged from 0.722 to 1.507 seconds. In the 8,192-token case, optimized prefill ranged from 3.530 to 7.809 seconds. This variability limits the precision of the latency estimates.

A [separate ten-pair repeat](../benchmark_results/flint_1_1_prefill/router-1024.json) kept the same 1,024 input IDs and 32 forced tokens, alternating first mode with a fresh KV cache on every request. The earlier slowdown did not recur. Median prefill fell from 714 to 618 ms (13.4%) and median total time from 1,440 to 1,352 ms (6.1%). All ten pairs had lower prefill and total time with the new router. The 33 logit vectors and seven greedy sequences matched both modes of the original comparison. The raw repeat is in the archive's `confirm1024/` subdirectory.

The final targeted DSW reruns passed 18,798 CPU checks and 34,669 checks in the CUDA suite, which also exercises the CPU KV reference and the shared Ripple NVFP4 implementation.

The DSW archive `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-router.PXUaLQWi/` contains the frozen baseline function, benchmark script, input fixture, individual trials, source hashes, raw logits and test logs. Run `test/test_flint_routing.jl` with Julia for a CPU-only check of selection and normalization.

### BF16-weight RMSNorm during Flint 1.1 decode

The DSW RTX PRO 5000 72GB ran a paired comparison on 2026-12-12 using the same resident native NVFP4 checkpoint, packed prefill and stable router. Each mode had one warmup per prompt size. Six pairs per shape alternated the first mode and used fresh caches with the same 32 forced tokens. Each phase was synchronized. Total latency is the median of within-trial sums. [Trial data, paired wins, trace counts and hashes](../benchmark_results/flint_1_1_decode/rmsnorm.json)

| Prompt tokens | Decode before → after (tokens/s) | Faster decode pairs | Prefill before → after (ms) | Total before → after (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 42.14 → 47.91 | 5/6 | 373 → 369 | 1,134 → 1,038 |
| 1,024 | 40.70 → 44.95 | 6/6 | 633 → 646 | 1,427 → 1,362 |
| 4,096 | 41.66 → 44.18 | 6/6 | 1,499 → 1,478 | 2,267 → 2,203 |
| 8,192 | 36.28 → 39.84 | 5/6 | 3,734 → 3,670 | 4,618 → 4,473 |

All 132 Float32 logit vectors matched bitwise across both modes and the previous router archive. All seven greedy outputs matched. At 1,024 tokens, prefill took longer in all six pairs and the median rose 2.0%. Median prefill plus decode fell 4.6% at that size. The 8,192-token run includes long outliers on the shared host, including one 3.98-second reference decode and one 1.98-second optimized decode. No trials were dropped.

The BF16 weight vector used to require a separate Float32 conversion before each output broadcast. The updated path loads BF16 directly. For single-token 2,048-row hidden states and 128-row heads with 4 or 32 columns, a fused kernel reproduces the original CUDA.jl grouping. On this GPU, the 2,048-row reduction used four blocks of 640 threads. Grouping the sums into a fixed binary tree changed rounding in the initial probe. The implementation caches the reduction geometry per CUDA context and uses CUDA.jl's sum for unsupported layouts. Float32-weight normalization keeps its existing dispatch.

CUPTI recorded all 197 fused normalizations at forced step five following 128 prompt tokens. Kernel launches fell from 2,599 to 2,106 and pool allocations from 1,358 to 865. Both traces contained 1,190 FP4 GEMMs and 47 fused expert packing kernels. Profiling ran outside the timing loop.

The targeted CUDA suite passed all 34,920 checks, including 242 BF16 normalization checks and nine geometry checks. The latter exercise the fused kernel directly for six reduction block sizes.

The archive at `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-norm.axZIz4a1/` includes `benchmark_flint_norm.jl`, both traces, raw logits, the six-repeat fixture, the source snapshot, the geometry probe and `validate_norm.py`. Run the standalone benchmark in a fresh output directory with the model path and fixture as its first two arguments. The targeted kernel tests are in [test_flint_decode_kernels.jl](../test/test_flint_decode_kernels.jl).

### Fused query and key normalization with RoPE

A second DSW run compared two implementations with the preceding BF16 single-token norm enabled in both. The new implementation also normalizes 128-row query and key heads during prefill and combines the final scaling with rotary embedding in sliding-attention layers. A chunk spanning multiple 2,048-position windows now uses the cached tables one window at a time. The reduction order is selected from the full input dimensions before splitting writes into windows. For 32 heads and a 4,096-token chunk on this GPU, CUDA.jl uses a serial reduction for 131,072 columns. The kernel keeps that reduction and combines the remaining output work.

| Prompt tokens | Prefill before → after (s) | Prefill change | Prefill + 32 steps before → after (s) | Total change |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.394 → 0.399 | +1.1% | 1.093 → 1.094 | +0.04% |
| 1,024 | 0.641 → 0.641 | −0.1% | 1.348 → 1.355 | +0.5% |
| 4,096 | 1.532 → 1.254 | −18.2% | 2.266 → 1.982 | −12.5% |
| 8,192 | 3.751 → 3.007 | −19.8% | 5.004 → 3.746 | −25.1% |

Each entry is the median of six fresh-cache requests per mode, alternating first mode. Times in this table are from a separate run and have their own baseline. All twelve long-input pairs improved in both prefill and total time. At 8,192 tokens, two reference decode trials took over 1.4 seconds on the shared host. Decode alone was faster in three of six pairs at that size. The main gain was in long prefill. All 132 logit vectors and seven greedy outputs matched bitwise or token for token across both modes and the preceding archive. [Measurements and input hashes](../benchmark_results/flint_1_1_decode/head_norm.json)

At forced step five, CUPTI recorded 70 combined normalization and rotation launches in place of 70 separate pairs. Launches fell from 2,106 to 2,036 and pool allocations from 865 to 795. FP4 GEMM count was unchanged at 1,190. The archive `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-head-norm.7ZJI7xfK/` includes the benchmark, source snapshot, timings, raw logits, CUPTI traces and validation script. The targeted regression includes 72 additional checks for window boundaries, concurrency, retained results and fallback shapes.

### Single-token attention workspace

One native forward now allocates Q, K, V, the output projection and split-K partials once for all layers. A layer can normalize its private Q and K in place. The KV append writes separate cache storage before the next projection. Once the partials kernel has consumed the query, the merge writes back into its projection buffer. The scratch belongs to one forward and never becomes the returned logits or stored KV. Multi-token calls and unaligned projections retain the allocating path.

At forced step five following 128 input tokens the DSW CUPTI trace recorded 795 → 408 pool allocations, down 48.7%. The 49 layers previously allocated eight arrays each. They now share five, a saving of 387 allocations. Both modes issued 2,036 kernel launches, including 1,190 FP4 matrix multiplies, 49 KV writes and 49 pairs of split-K kernels. [Six-pair measurements and trace counts](../benchmark_results/flint_1_1_decode/workspace.json)

| Prompt tokens | Median 32-step decode before → after (ms) | Faster decode pairs | Median total before → after (ms) |
| ---: | ---: | ---: | ---: |
| 128 | 726 → 710 | 3/6 | 1,122 → 1,129 |
| 1,024 | 953 → 1,299 | 1/6 | 1,773 → 2,211 |
| 4,096 | 747 → 728 | 5/6 | 2,005 → 1,983 |
| 8,192 | 739 → 758 | 2/6 | 3,744 → 3,747 |

Allocation savings were consistent with the source changes. Timing results varied. At 1,024 tokens even the unchanged prefill path took 15.5% longer by median on the shared host. The table includes every measured trial. All 132 logit vectors and seven greedy generations matched both modes and the prior head-normalization archive.

The [workspace tests](../test/test_flint_decode_workspace.jl) overwrite every temporary with NaNs after submission, check the retained KV bits, exercise the external-history fallback and retry a failed forward with a different token. Concurrent requests use independent caches. The archive at `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-workspace.MW3CzhmJ/` contains the paired benchmark, frozen sources, full logits, CUPTI traces and validation script.

### Single-token embedding and residual normalization

The embedding kernel reads one validated token directly into a private Float32 column. With a 2,048-row hidden state and BF16 norm weights, the next kernel adds each residual branch in Float32 before squaring. It updates the private residual column and writes normalized values into the output projection buffer after all branch reads finish. The final layer retains separate column selection and head normalization. The public logits and cache never refer to scratch. A 2,048-wide synthetic model checks every layer's KV and every logit against an unbuffered forward, including a failed forward followed by a retry and independent concurrent requests.

Both benchmark modes skipped the redundant final one-column slice, removing one allocation and one launch from the prior workspace baseline. At forced step five after a 128-token prompt, the remaining optimizations reduced pool allocations from 407 to 208 and launches from 2,035 to 1,934. Both traces recorded 1,190 FP4 GEMMs and 49 KV writes. The optimized trace contains one embedding kernel and 97 fused residual updates. These counts describe allocation calls and launches per step. They do not measure peak GPU memory.

| Prompt tokens | Median 32-step decode before → after (ms) | Faster decode pairs | Median total before → after (ms) |
| ---: | ---: | ---: | ---: |
| 128 | 721 → 746 | 1/6 | 1,127 → 1,124 |
| 1,024 | 730 → 711 | 4/6 | 1,388 → 1,376 |
| 4,096 | 776 → 756 | 2/6 | 2,086 → 2,053 |
| 8,192 | 821 → 787 | 4/6 | 4,048 → 3,972 |

Six alternating pairs per shape used fresh KV caches and 32 fixed decode steps. Decode slowed by 3.4% at 128 prompt tokens. The other three median decode times decreased by 2.5%–4.1%, with mixed paired results. Full logit bits on 132 vectors and all seven greedy sequences matched the preceding implementation. [Full data and repeat measurements](../benchmark_results/flint_1_1_decode/residual.json)

The 1,024-token case was repeated with three modes to investigate the earlier workspace slowdown. Each of the six permutations ran twice in a single process. All modes used the same checkpoint, input, cache budget and final one-column selection. All 33 full-vocabulary vectors matched. The following values are medians over 12 requests per mode. Each phase and total are aggregated independently.

| Mode | Prefill (ms) | Decode (ms) | Total (ms) |
| --- | ---: | ---: | ---: |
| Allocating attention | 666.4 | 729.3 | 1,404.6 |
| Attention workspace | 648.6 | 729.7 | 1,371.4 |
| Workspace and fused updates | 661.3 | 700.1 | 1,358.2 |

The earlier 24.7% total-time regression did not recur. The combined version improved total time in 10 of 12 rounds versus allocating attention and in 9 of 12 versus workspace alone. The combined median total was 3.3% lower than allocating attention. The DSW archive at `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-residual.Y6XjJ0Jj/` contains the paired runner, three-mode repeat, raw output and `validate_residual.py`. Run the validator with the workspace archive as its only argument.

### Single-token router and expert merge buffers

The Float32 router multiplies a matrix by a single column. CUDA.jl selected cuBLAS GEMM with device alpha and beta for this case. Each of the 47 sparse layers allocated two scalar buffers, an output column and a merged expert column. Each native decode forward now supplies three buffers shared by those layers. They hold both scalars, the router logits and the merged result. The cuBLAS handle and compute type come from the current task. Layers still copy the small router output back to the host before selecting the experts. Direct expert calls without a workspace keep independent results.

For the fifth forced token after 128 input tokens, CUPTI recorded 208 → 23 pool allocation calls and 94 → 1 host-to-device copies. All 94 four-byte allocations disappeared. Device-to-host copies stayed at 47, stream synchronizations at 95 and kernel launches at 1,934. Both modes executed 47 router projections, 47 expert merges and 1,190 native FP4 GEMMs. This is an allocation-count result. GPU memory capacity and throughput do not scale with that count.

| Prompt tokens | Median 32-step decode before → after (ms) | Faster decode pairs | Median total before → after (ms) |
| ---: | ---: | ---: | ---: |
| 128 | 680 → 667 | 5/6 | 1,045 → 1,038 |
| 1,024 | 672 → 673 | 2/6 | 1,277 → 1,290 |
| 4,096 | 704 → 695 | 5/6 | 1,898 → 1,889 |
| 8,192 | 703 → 691 | 5/6 | 3,729 → 3,656 |

These six alternating pairs per shape ran separately from the earlier comparisons on the same DSW GPU. Both modes used the attention workspace, direct token embedding and residual fusion. Median decode throughput changed by −0.16% to +1.98%. The 1,024-token total rose by 1.05%. All 132 full-vocabulary outputs matched bit for bit across modes and the earlier residual run. All seven greedy sequences matched. [Trials, source hashes and trace counts](../benchmark_results/flint_1_1_decode/gate.json)

The archive at `/jfs/application/user/bgl/models/lifeai-oracles/flint-v1.1-gate.NLGlW2AF/` contains the frozen runner, validator, full logits and timing data. The [workspace regression](../test/test_flint_decode_workspace.jl) checks coefficient and output addresses, the 256 × 2,048 projection against ordinary matrix multiplication, nonfinite rejection, task isolation and retention of results without a workspace.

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
