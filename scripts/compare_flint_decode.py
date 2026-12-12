#!/usr/bin/env python3
"""Compare Flint benchmark runs, rejecting any logit or greedy drift."""

import argparse
import hashlib
import json
import math
from array import array
from collections import Counter
from pathlib import Path
from statistics import median


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_ids(ids, vocabulary, limit, label):
    if (not isinstance(ids, list) or not 0 < len(ids) <= limit
            or any(type(token) is not int or not 0 <= token < vocabulary for token in ids)):
        raise ValueError(f"incomplete or invalid token IDs for {label}")


def validate_logits(path, ids, vocabulary):
    # Equal hashes alone also accept two identically corrupted outputs.
    # Read one vocabulary vector at a time and verify the recorded winner.
    with path.open("rb") as stream:
        for step, token in enumerate(ids):
            row = array("f")
            row.fromfile(stream, vocabulary)
            if not all(map(math.isfinite, row)) or row[token] != max(row):
                raise ValueError(f"nonfinite logits or wrong top token at {path} step {step}")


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


def trace_counts(path, *, routing=False, graph=False, attention=False):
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
    if any("_flint_sm120_" in name for name in gpu):
        counts["grouped_gate_up"] = sum("_flint_sm120_gate_up_kernel" in name for name in gpu)
        counts["grouped_down"] = sum("_flint_sm120_down_kernel" in name for name in gpu)
    if graph:
        counts["cuGraphLaunch"] = host["cuGraphLaunch"]
    if attention:
        counts["reference_partials"] = sum("_flint_long_attention_partials_kernel" in name for name in gpu)
        counts["parallel_partials"] = sum("_flint_single_partials_kernel" in name for name in gpu)
        counts["attention_merges"] = sum("_flint_long_attention_merge_kernel" in name for name in gpu)
    if routing or graph or attention:
        for api in ("cuStreamSynchronize", "cuMemcpyHtoDAsync_v2", "cuMemcpyDtoHAsync_v2"):
            counts[api] = host[api]
        counts["device_routes"] = sum("_flint_route_kernel" in name for name in gpu)
        for stage in ("gate_up", "down"):
            counts["device_" + stage] = sum(f"_flint_device_{stage}_kernel" in name for name in gpu)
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
    vocabulary = config["vocab_size"]
    if type(vocabulary) is not int or vocabulary <= 0 or fixture["decode_steps"] < 1:
        raise ValueError("invalid vocabulary or decode length")
    for run in (a, b):
        for item in run["quality"]:
            validate_ids(item["token_ids"], vocabulary, fixture["quality_tokens"], item["name"])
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
            validate_ids(case["top1_ids"], vocabulary, steps + 1, name)
            if len(case["top1_ids"]) != steps + 1:
                raise ValueError(f"missing top tokens for {name}")
            path = folder / case["logits_file"]
            if path.stat().st_size != 4 * (steps + 1) * a["vocab_size"]:
                raise ValueError(f"incorrect logit byte count for {path}")
            logits.append(sha256(path))
        if logits[0] != logits[1] or left["top1_ids"] != right["top1_ids"]:
            raise ValueError(f"logits differ for {name}")
        validate_logits(before / left["logits_file"], left["top1_ids"], vocabulary)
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
    routing = "device_routing" in a or "device_routing" in b
    grouped = "grouped_decode" in a or "grouped_decode" in b
    graph = "cuda_graph" in a or "cuda_graph" in b
    attention = "parallel_attention" in a or "parallel_attention" in b
    if sum((routing, grouped, graph, attention)) > 1:
        raise ValueError("only one benchmark variant may change")
    traces = [folder / "decode.trace.json" for folder in (before, after)]
    if any(p.exists() for p in traces):
        (meta, first), (other, second) = (trace_counts(path, routing=routing, graph=graph, attention=attention) for path in traces)
        spec = fixture["cases"][0]
        step = meta["forced_step"]
        if (meta != other or meta["device"] != config["device"] or meta["prompt_tokens"] != len(spec["prompt_ids"])
                or not 1 <= step <= steps or meta["token_id"] != spec["continuation_ids"][step - 1]):
            raise ValueError("traces must cover the same fixture step and device")
        result["trace"] = {"metadata": meta, "before": first, "after": second}
    if grouped or routing or graph or attention:
        feature = ("parallel_attention" if attention else "cuda_graph" if graph
                   else "device_routing" if routing else "grouped_decode")
        if a.get(feature) is not False or b.get(feature) is not True:
            raise ValueError(f"expected {feature} off before and on after")
        if a["timing"] != b["timing"] or "trace" not in result:
            raise ValueError("missing grouped timing or trace evidence")
        old, new = result["trace"]["before"], result["trace"]["after"]
        layers = old["fused_expert_packs"]
        if layers < 1 or new["fused_expert_packs"] != layers:
            raise ValueError("missing or inconsistent sparse layer coverage")
        if graph:
            if (old["cuGraphLaunch"] or new["cuGraphLaunch"] != 1 or new["cuLaunchKernelEx"]
                    or old["cuLaunchKernelEx"] < layers):
                raise ValueError("expected one graph replay and no direct kernel launches")
        if attention:
            merges = old["attention_merges"]
            if (merges < 1 or new["attention_merges"] != merges
                    or (old["reference_partials"], old["parallel_partials"]) != (merges, 0)
                    or (new["reference_partials"], new["parallel_partials"]) != (0, merges)
                    or old["cuLaunchKernelEx"] != new["cuLaunchKernelEx"]):
                raise ValueError("attention kernel mismatch")
        if graph or attention:
            for counts in (old, new):
                if (counts["device_routes"] != layers or counts["device_gate_up"] != layers
                        or counts["device_down"] != layers or counts["cuMemcpyDtoHAsync_v2"] != 1):
                    raise ValueError("graph and eager paths must cover all device routes")
        for stage in (() if graph or attention else ("gate_up", "down")):
            if (old.get("grouped_" + stage, 0) != (layers if routing else 0)
                    or new.get("grouped_" + stage, 0) != (0 if routing else layers)
                    or routing and (old["device_" + stage] or new["device_" + stage] != layers)):
                raise ValueError("grouped FP4 kernel coverage does not match sparse layers")
        if routing and (old["device_routes"] or new["device_routes"] != layers
                        or old["cuMemcpyDtoHAsync_v2"] != layers or new["cuMemcpyDtoHAsync_v2"] != 1):
            raise ValueError("unexpected route kernel or host transfer count")
        for index, row in enumerate(rows, start=1):
            single_steps = steps + int(row["prompt_tokens"] % fixture["chunk_size"] == 1)
            expected = 21 * layers * single_steps
            for repeat, (left, right) in enumerate(zip(row["before"]["trials"], row["after"]["trials"]), start=1):
                position = 1 + (index + repeat) % 2
                if (left["position"] != position or right["position"] != 3 - position
                        or left["grouped"] != (expected if routing or graph or attention else 0) or right["grouped"] != expected
                        or left["logical"] != right["logical"] or right["logical"] < expected):
                    raise ValueError("incorrect order, grouped projection count or logical work")
                if graph:
                    setup, replay = right["setup_and_first_s"], right["replay_s"]
                    if (min(setup, replay) <= 0 or steps <= 1
                            or not math.isclose(setup + replay, right["decode_s"], rel_tol=1e-9)):
                        raise ValueError("graph timings must include setup, first step and all replays")
            if graph:
                trials = row["after"]["trials"]
                row["after"]["setup_and_first_ms"] = 1000 * median(t["setup_and_first_s"] for t in trials)
                row["after"]["replay_tokens_per_second"] = (steps - 1) / median(t["replay_s"] for t in trials)
            row["faster_decode_pairs"] = sum(r["decode_s"] < l["decode_s"]
                for l, r in zip(row["before"]["trials"], row["after"]["trials"]))
        result["schema"] = ("flint-parallel-attention-comparison-v1" if attention
                            else "flint-cuda-graph-comparison-v1" if graph
                            else "flint-device-routing-comparison-v1" if routing
                            else "flint-grouped-decode-comparison-v1")
        result["timing"] = a["timing"]
    source = before.parent / "trace-source.json"
    if before.parent == after.parent and source.exists() and "trace" in result:
        origin = json.loads(source.read_bytes())
        if (origin["report_sha256"] != result["report_sha256"] or origin["phase"] not in ("all", "profile")
                or origin["rechecked_vectors_per_mode"] != (steps + 1 if origin["phase"] == "profile" else 0)):
            raise ValueError("trace provenance does not match the measured reports")
        if grouped or routing or graph or attention:
            expected_variant = ("attention" if attention else "graph" if graph else
                                "routing" if routing else "grouped")
            if origin["variant"] != expected_variant:
                raise ValueError("trace variant differs from the timed experiment")
        result["trace_source"] = origin
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.fixture, args.before, args.after), indent=2, allow_nan=False))
