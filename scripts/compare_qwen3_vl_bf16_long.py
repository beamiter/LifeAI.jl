#!/usr/bin/env python3
"""Compare free BF16 decisions separately from same-prefix vocabulary vectors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STEPS = 128
VOCAB = 151936
CASES = ("two_images", "video128")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def read_trace(root, name, expected):
    path = root / f"{name}.f32"
    if path.stat().st_size != STEPS * VOCAB * 4 or digest(path) != expected:
        raise ValueError(f"{name} trace length or checksum mismatch under {root}")
    return np.memmap(path, dtype="<f4", mode="r", shape=(STEPS, VOCAB))


def measure(actual, oracle, cuda_ids, forced_top, free_ids):
    """The independent trajectories share context through their first differing decision."""
    n, vocab = actual.shape
    for ids in (cuda_ids, forced_top, free_ids):
        if len(ids) != n or any(type(x) is not int or not 0 <= x < vocab for x in ids):
            raise ValueError("invalid decision sequence")
    if oracle.shape != (n, vocab):
        raise ValueError("different vocabulary shapes")
    prefix = next((i for i in range(n) if cuda_ids[i] != free_ids[i]), n)
    if forced_top[:prefix + 1] != free_ids[:prefix + 1]:
        raise ValueError("forced and free HF decisions differ before their contexts diverge")
    disagreements, tied = [], []
    maxima, means, cosines, relative = [], [], [], []
    for i in range(n):
        a, b = actual[i].astype(np.float64), oracle[i].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"non-finite values at step {i + 1}")
        u, v = cuda_ids[i], forced_top[i]
        if a.argmax() != u or b.argmax() != v:
            raise ValueError(f"decision/logits mismatch at step {i + 1}")
        delta = np.abs(a - b)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if not na or not nb:
            raise ValueError("zero vocabulary vector")
        maxima.append(float(delta.max()))
        means.append(float(delta.mean()))
        cosines.append(float(np.dot(a, b) / (na * nb)))
        relative.append(float(np.linalg.norm(delta) / nb))
        if u != v:
            if b[u] == b[v]:
                tied.append(i + 1)
            disagreements.append(dict(step=i + 1, cuda_id=u, hf_id=v,
                                      cuda_advantage=float(a[u] - a[v]),
                                      hf_advantage=float(b[v] - b[u])))
    return dict(steps=n, free_prefix_tokens=prefix, first_free_difference=None if prefix == n else prefix + 1,
                same_prefix_argmax_matches=n - len(disagreements), hf_tied_disagreements=tied,
                same_prefix_disagreements=disagreements, max_abs=max(maxima),
                mean_abs=float(np.mean(means)), min_cosine=min(cosines), mean_cosine=float(np.mean(cosines)),
                max_relative_l2=max(relative))


def compare(cuda_dir, reference_dir):
    inputs, outputs = cuda_dir / "summary.json", reference_dir / "reference.json"
    cuda, ref = json.loads(inputs.read_text()), json.loads(outputs.read_text())
    if digest(inputs) != ref["teacher_summary_sha256"]:
        raise ValueError("teacher summary mismatch")
    if not cuda["model_sha256"] or ref["model_sha256"] != cuda["model_sha256"]:
        raise ValueError("different model weights")
    for summary in (cuda, ref):
        if (summary["dtype"], summary["token_id_base"]) != ("bfloat16", 0):
            raise ValueError("expected BF16 and zero-based token IDs")
        if tuple(r["name"] for r in summary["results"]) != CASES:
            raise ValueError("incomplete long reference")
    if ref["device"] != "cpu" or not ref["eos_disabled"]:
        raise ValueError("expected fixed length CPU reference")
    results = {}
    for row, reference in zip(cuda["results"], ref["results"]):
        name = row["name"]
        if not row["dynamic_reused_exact"] or row["position"] != len(row["prompt_ids"]) + STEPS - 1:
            raise ValueError(f"invalid CUDA cache trace for {name}")
        if not reference["teacher_forced"] or reference["logits_shape"] != [STEPS, VOCAB]:
            raise ValueError("expected a teacher-forced reference with full logits")
        if reference["prompt_ids"] != row["prompt_ids"] or reference["conditioning_ids"] != row["generated_ids"]:
            raise ValueError("different prompt or decoder input")
        if name == "video128" and row["rgb_sha256"] != digest(cuda_dir / "video128.rgb"):
            raise ValueError("video RGB mismatch")
        actual = read_trace(cuda_dir, name, row["logits_sha256"])
        expected = read_trace(reference_dir, name, reference["logits_sha256"])
        metrics = measure(actual, expected, row["generated_ids"],
                          reference["model_argmax_ids"], reference["independent_greedy_ids"])
        results[name] = dict(prompt_tokens=len(row["prompt_ids"]), position=row["position"],
            historical_steps=row["historical_steps"], cuda_sha256=row["logits_sha256"],
            hf_sha256=reference["logits_sha256"], valid_kv_sha256=row["valid_kv_sha256"],
            cuda_greedy_ids=row["generated_ids"], hf_greedy_ids=reference["independent_greedy_ids"],
            **metrics)
    return dict(checkpoint="Qwen/Qwen3-VL-2B-Instruct", model_sha256=cuda["model_sha256"],
        dtype="bfloat16", device=cuda["device"], julia=cuda["julia"], cuda=cuda["cuda"],
        transformers=ref["transformers_version"], torch=ref["torch_version"], threads=ref["threads"],
        teacher_sha256=digest(inputs), reference_sha256=digest(outputs), verifier_sha256=cuda["verifier_sha256"],
        exporter_sha256=ref["script_sha256"], comparison_sha256=digest(Path(__file__)),
        dynamic_reused_exact=True, token_id_base=0, step_base=1, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda_dir", type=Path)
    parser.add_argument("reference_dir", type=Path)
    opts = parser.parse_args()
    print(json.dumps(compare(opts.cuda_dir, opts.reference_dir), indent=2, allow_nan=False))
