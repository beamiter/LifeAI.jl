#!/usr/bin/env python3
"""Compare Float32 greedy traces or measure BF16 free and same-prefix agreement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read_logits(root, row, index):
    data = (root / f"{index}.f32").read_bytes()
    if sha256(data).hexdigest() != row["logits_sha256"]:
        raise ValueError(f"row {index} logits digest mismatch under {root}")
    logits = np.frombuffer(data, dtype="<f4").reshape(8, 151936)
    argmax = row["model_argmax_ids"] if row.get("teacher_forced") else row["generated_ids"]
    if not np.isfinite(logits).all() or logits.argmax(axis=1).tolist() != argmax:
        raise ValueError(f"invalid greedy trace under {root}, row {index}")
    return logits


def compare(oracle, batch):
    reference = json.loads((oracle / "reference.json").read_text())
    actual = json.loads((batch / "summary.json").read_text())
    bf16 = reference["dtype"] == "bfloat16"
    if bf16:
        if not reference.get("teacher_summary_sha256") == sha256((batch / "summary.json").read_bytes()).hexdigest():
            raise ValueError("teacher summary digest mismatch")
        if not reference.get("model_sha256") or reference["model_sha256"] != actual.get("model_sha256"):
            raise ValueError("checkpoint weight hashes differ")
    if (actual["token_id_base"] != 0 or reference["dtype"] != actual["dtype"] or
            reference["dtype"] not in ("float32", "bfloat16")):
        raise ValueError("expected matching Float32 or BF16 traces and zero-based IDs")
    if len(reference["results"]) != 3 or len(actual["results"]) != 3:
        raise ValueError("expected the image, video and mixed chat")
    metrics = []
    for i, (a, b) in enumerate(zip(reference["results"], actual["results"]), 1):
        if a["prompt_ids"] != b["prompt_ids"] or a["generated_ids"] != b["generated_ids"]:
            raise ValueError(f"row {i} input or greedy IDs differ")
        if bool(a.get("teacher_forced")) != bf16 or b.get("teacher_forced"):
            raise ValueError("expected free CUDA generation and forcing only on the BF16 reference")
        if bf16 and (a["conditioning_ids"] != b["generated_ids"] or len(a["independent_greedy_ids"]) != 8):
            raise ValueError("BF16 comparison requires matching prefixes and a free 8-token trace")
        lhs = read_logits(oracle, a, i)
        rhs = read_logits(batch, b, i)
        # Retain the per-step Float32 gates from Chapters 46 and 149.
        lhs, rhs = lhs.astype(np.float64), rhs.astype(np.float64)
        delta = np.abs(lhs - rhs)
        errors, means = delta.max(axis=1), delta.mean(axis=1)
        norm = np.linalg.norm(lhs, axis=1)
        relative = np.linalg.norm(delta, axis=1) / norm
        cosine = (lhs * rhs).sum(axis=1) / (norm * np.linalg.norm(rhs, axis=1))
        top = np.partition(lhs, -2, axis=1)[:, -2:]
        margins = top[:, 1] - top[:, 0]
        if not bf16 and not np.all((errors <= 1e-4) & (means <= 2e-5) & (relative <= 5e-6) &
                      (cosine >= 0.99999999) & (2 * errors < margins)):
            raise ValueError(f"row {i} Float32 gate failed: {errors=}, {means=}, "
                             f"{relative=}, {cosine=}, {margins=}")
        metrics.append(dict(row=i, prompt_tokens=len(a["prompt_ids"]),
                            generated_ids=a["generated_ids"], max_abs=errors.tolist(),
                            mean_abs=means.tolist(), relative_l2=relative.tolist(),
                            cosine=cosine.tolist(), greedy_margin=margins.tolist(),
                            reference_sha256=a["logits_sha256"], cuda_sha256=b["logits_sha256"],
                            independent_greedy_ids=a.get("independent_greedy_ids", a["generated_ids"]),
                            reference_argmax_ids=lhs.argmax(axis=1).tolist(),
                            same_prefix_argmax_matches=int(np.sum(lhs.argmax(axis=1) == rhs.argmax(axis=1))),
                            independent_greedy_matches=sum(x == y for x, y in zip(
                                a.get("independent_greedy_ids", a["generated_ids"]), b["generated_ids"]))))
    return dict(transformers=reference["transformers_version"], torch=reference["torch_version"],
                exporter_sha256=reference["script_sha256"], verifier_sha256=actual["script_sha256"],
                prompt_ids_exact=True, greedy_tokens_exact=(24 if not bf16 else None), vocab_size=151936,
                dtype=reference["dtype"], metrics_only=bf16,
                max_abs_limit=(None if bf16 else 1e-4), results=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("cuda_batch", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.cuda_batch), indent=2))
