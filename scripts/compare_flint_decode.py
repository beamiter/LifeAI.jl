#!/usr/bin/env python3
"""Compare Flint benchmark runs, rejecting any logit or greedy drift."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timings(case, repeats):
    trials = case["trials"]
    if len(trials) != repeats or not trials:
        raise ValueError(f"unexpected trial count for {case['name']}")
    prefill = [t["prefill_s"] for t in trials]
    decode = [t["decode_s"] for t in trials]
    if any(t <= 0 or not math.isfinite(t) for t in prefill + decode):
        raise ValueError(f"invalid timings for {case['name']}")
    return {
        "prefill_ms": round(1000 * median(prefill), 3),
        "decode_tokens_per_second": round(case["decode_steps"] / median(decode), 4),
        "total_ms": round(1000 * median(p + d for p, d in zip(prefill, decode)), 3),
        "trials": trials,
    }


def trace_counts(path):
    trace = json.loads(path.read_bytes())
    events = trace["traceEvents"]
    host = Counter(e["name"] for e in events if e["cat"] == "CUDA host API")
    gpu = [e["name"] for e in events if e["cat"] == "GPU"]
    if not host or not gpu:
        raise ValueError(f"incomplete trace in {path}")
    metadata = trace["metadata"].copy()
    metadata.pop("profiled_wall_ms", None)
    counts = {
        "sha256": sha256(path),
        "cuLaunchKernelEx": host["cuLaunchKernelEx"],
        "cuMemAllocFromPoolAsync": host["cuMemAllocFromPoolAsync"],
    }
    if path.name == "layer.trace.json":
        for api in ("cuStreamSynchronize", "cuMemcpyHtoDAsync_v2", "cuMemcpyDtoHAsync_v2"):
            counts[api] = host[api]
        for stage in ("gather", "silu_pack", "scatter"):
            counts[stage] = sum(f"_flint_prefill_{stage}_kernel" in name for name in gpu)
    else:
        counts["fused_expert_packs"] = sum("_flint_expert_pack_kernel" in name for name in gpu)
    return metadata, counts


def paired_layer(before, after, device):
    result = {}
    for name, folder in (("before", before), ("after", after)):
        meta, counts = trace_counts(folder / "layer.trace.json")
        if (meta["device"] != device or meta != result.setdefault("metadata", meta)
                or not meta["input_sha256"] or not meta["output_sha256"]):
            raise ValueError("sparse layer input, output or trace configuration mismatch")
        samples = json.loads((folder / "layer.json").read_bytes())["trials_ms"]
        if len(samples) != 7 or any(t <= 0 or not math.isfinite(t) for t in samples):
            raise ValueError(f"invalid {name} layer trials")
        result[name] = dict(counts, trials_ms=samples, median_ms=median(samples))
    launches = [result["after"][s] for s in ("gather", "silu_pack", "scatter")]
    if not launches[0] or len(set(launches)) != 1 or result["before"]["silu_pack"]:
        raise ValueError("expected one gather, activation pack and scatter per active expert")
    return result


def compare(fixture_path, before, after):
    fixture = json.loads(fixture_path.read_bytes())
    paths = [folder / "lifeai-w4a4.json" for folder in (before, after)]
    a, b = [json.loads(p.read_bytes()) for p in paths]
    keys = ("device", "julia", "cuda_jl", "backend", "kv_dtype", "activation_dtype",
            "weight_dtype", "nvfp4_revision", "vocab_size", "fixture_sha256", "prompt_chunk_size")
    config = {k: a[k] for k in keys}
    if any(a[k] != b[k] for k in keys) or not a["nvfp4_revision"]:
        raise ValueError("different benchmark configurations or missing checkpoint revision")
    if a["fixture_sha256"] != sha256(fixture_path) or a["prompt_chunk_size"] != fixture["chunk_size"]:
        raise ValueError("fixture mismatch")
    for run in (a, b):
        for group, items in (("cases", "cases"), ("quality", "quality_cases")):
            if not run["complete"] or not run[group] or (
                [c["name"] for c in run[group]] != [c["name"] for c in fixture[items]]
            ):
                raise ValueError(f"incomplete or mismatched {group}")
    if a["quality"] != b["quality"]:
        raise ValueError("greedy generations differ")
    steps = fixture["decode_steps"]
    rows = []
    for spec, left, right in zip(fixture["cases"], a["cases"], b["cases"]):
        name = spec["name"]
        tokens = len(spec["prompt_ids"])
        logits = []
        for folder, case in ((before, left), (after, right)):
            if (case["prompt_tokens"] != tokens or case["decode_steps"] != steps
                    or len(spec["continuation_ids"]) != steps or case["logits_steps"] != list(range(steps + 1))):
                raise ValueError(f"unexpected shape for {name}")
            path = folder / case["logits_file"]
            if path.stat().st_size != 4 * (steps + 1) * a["vocab_size"]:
                raise ValueError(f"incorrect logit byte count for {path}")
            logits.append(sha256(path))
        if logits[0] != logits[1] or left["top1_ids"] != right["top1_ids"]:
            raise ValueError(f"logits differ for {name}")
        rows.append({
            "prompt_tokens": tokens, "bitwise_equal_vectors": steps + 1, "logits_sha256": logits[0],
            "before": timings(left, fixture["repeats"]), "after": timings(right, fixture["repeats"]),
        })
    result = {
        "schema": "flint-decode-comparison-v1", "configuration": config, "forced_steps": steps,
        "report_sha256": dict(zip(("before", "after"), map(sha256, paths))),
        "identical_greedy_sequences": len(a["quality"]), "cases": rows,
    }
    if "mode" in a or "mode" in b:
        if (a.get("mode"), b.get("mode")) != ("before", "after") or a["timing"] != b["timing"]:
            raise ValueError("expected paired reference and optimized runs")
        for index, row in enumerate(rows, start=1):
            for repeat, (left, right) in enumerate(zip(row["before"]["trials"], row["after"]["trials"]), start=1):
                position = 1 + (index + repeat) % 2
                if (left["position"] != position or right["position"] != 3 - position
                        or left["sparse_calls"] <= 0 or left["sparse_calls"] != right["sparse_calls"]):
                    raise ValueError("inconsistent paired trial order or sparse layer coverage")
        result["schema"] = "flint-prefill-comparison-v1"
        result["timing"] = a["timing"]
        result["sparse_layer"] = paired_layer(before, after, config["device"])
    traces = [folder / "decode.trace.json" for folder in (before, after)]
    if any(p.exists() for p in traces):
        (meta, first), (other, second) = map(trace_counts, traces)
        spec = fixture["cases"][0]
        step = meta["forced_step"]
        if (meta != other or meta["device"] != config["device"] or meta["prompt_tokens"] != len(spec["prompt_ids"])
                or not 1 <= step <= steps or meta["token_id"] != spec["continuation_ids"][step - 1]):
            raise ValueError("traces must cover the same fixture step and device")
        result["trace"] = {"metadata": meta, "before": first, "after": second}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.fixture, args.before, args.after), indent=2, allow_nan=False))
