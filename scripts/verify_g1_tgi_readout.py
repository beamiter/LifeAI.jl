#!/usr/bin/env python3
"""Refit the action controls and score a frozen readout on verified G1 endpoints."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_g1_tgi_contacts import force_z, require, same, verify


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def candidates():
    for mode in ("pair", "previous", "current"):
        yield dict(mode=mode, gamma=0., penalty=.01)
    for mode in ("pair", "change", "absolute", "quadratic", "combined"):
        for penalty in (.0001, .001, .01, .1):
            if (mode, penalty) != ("pair", .01):
                yield dict(mode=mode, gamma=0., penalty=penalty)
    for gamma in (.5, 2.):
        for penalty in (1e-6, 1e-5, 1e-4):
            yield dict(mode="change", gamma=gamma, penalty=penalty)


def features(rows, mode):
    a = np.asarray([r["action"] for r in rows], dtype=float)
    b = np.asarray([r["previous_action"] for r in rows], dtype=float)
    require(a.shape == b.shape == (len(rows), 29), "wrong action shape")
    d = a - b
    if mode == "current":
        return a
    if mode == "previous":
        return b
    if mode == "pair":
        return np.c_[a, b]
    if mode == "change":
        return np.c_[a, b, d]
    if mode == "absolute":
        return np.c_[a, b, d, abs(d)]
    if mode == "quadratic":
        return np.c_[a, b, d, d*d, a*a, a*d]
    require(mode == "combined", "unknown readout")
    return np.c_[a, b, d, abs(d), abs(a), a*a, d*d, a*d]


def labels(rows):
    return np.asarray([r["contact"] + force_z(r) for r in rows], dtype=float)


def predict(training, rows, spec):
    require(all(r["split"] == "train" for r in training), "training split changed")
    x, y = features(training, spec["mode"]), labels(training)
    center, scale, mu = x.mean(0), x.std(0).clip(.01), y.mean(0)
    z = (x-center)/scale

    def kernel(v):
        d = np.sum(v*v, axis=1)[:, None] + np.sum(z*z, axis=1)[None, :] - 2*v@z.T
        return np.exp(-spec["gamma"] * d.clip(0) / z.shape[1])

    if spec["gamma"] > 0:
        normal, target = kernel(z), y-mu
    else:
        normal, target = z.T@z, z.T@(y-mu)
    normal.flat[::normal.shape[0]+1] += len(z)*spec["penalty"]
    w = np.linalg.solve(normal, target)
    pred = np.empty((len(rows), 4))
    for i in range(0, len(rows), 128):
        v = (features(rows[i:i+128], spec["mode"])-center)/scale
        pred[i:i+128] = (kernel(v) if spec["gamma"] else v)@w + mu
    require(np.isfinite(pred).all(), "nonfinite independent prediction")
    pred[:, :2] = pred[:, :2].clip(0, 1)
    pred[:, 2:] = pred[:, 2:].clip(0)
    return pred


def check_fit(train, fit):
    grid = list(candidates())
    seeds = sorted({r["seed"] for r in train})
    require(len(seeds) >= 2 and len(fit["folds"]) == len(seeds), "missing folds")
    sums = np.zeros((len(grid), 2))
    total = 0
    for seed, fold in zip(seeds, fit["folds"], strict=True):
        sub = [r for r in train if r["seed"] != seed]
        val = [r for r in train if r["seed"] == seed and r["t"] > 0]
        expected = dict(validation_seed=seed, training_seeds=[i for i in seeds if i != seed],
                        training=len(sub), validation=len(val))
        require(fold == expected and val, "invalid seed fold")
        total += 2*len(val)
        truth = labels(val)
        for k, spec in enumerate(grid):
            e = predict(sub, val, spec) - truth
            sums[k] += [np.square(e[:, :2]).sum(), np.abs(e[:, 2:]).sum()]
    errors = sums / total
    best, ratio = 0, 1.
    for k, (choice, spec, score) in enumerate(zip(fit["choices"], grid, errors, strict=True)):
        r = float(np.sqrt(np.prod(score.clip(1e-12) / errors[0].clip(1e-12))))
        allowed = bool((score <= errors[0]).all())
        same(choice, dict(**spec, brier=float(score[0]), force_mae_n=float(score[1]),
                          eligible=allowed, geometric_ratio=r), "candidate")
        if allowed and r < ratio:
            best, ratio = k, r
    require(best+1 == fit["selected_index"], "different training-only selection")
    return grid[best]


def check_predictions(rows, folder, predictions, digest_hex):
    source = folder / "predictions.jsonl"
    require(digest(source) == digest_hex, "action prediction hash mismatch")
    saved = np.empty_like(predictions)
    with source.open() as f:
        for index, (row, line, expected) in enumerate(zip(rows, f, predictions, strict=True)):
            record = json.loads(line)
            require((record["episode"], record["target"]) == (row["episode"], row["t"]),
                    "duplicate, missing or misaligned action prediction")
            values = np.asarray([record["probability"], record["fz"]], dtype=float)
            require(values.shape == (2, 2) and (values >= 0).all() and (values[0] <= 1).all(),
                    "invalid probability or force")
            saved[index] = values.ravel()
    require(np.isfinite(saved).all() and np.allclose(saved, predictions, rtol=1e-8, atol=1e-9),
            "Julia and independent action predictions differ")
    return saved


def compare(trace, fit_dir, prediction_dir, motion_dir, output):
    fit = json.loads((fit_dir / "fit.json").read_bytes())
    prediction = json.loads((prediction_dir / "report.json").read_bytes())
    require(fit["schema"] == "g1-action-fit-v1" and prediction["schema"] == "g1-action-prediction-v1",
            "incorrect readout schema")
    require(fit["checkpoint_sha256"] == prediction["checkpoint_sha256"] == digest(fit_dir / "readout.jls"),
            "readout checkpoint mismatch")
    motion = motion_dir / "forecasts.jsonl"
    audit = verify(trace, motion_dir / "contacts.json", motion)
    motion_identity = json.loads((motion_dir / "contacts.json").read_bytes())
    require("selected" in motion_identity["method"], "expected corrected motion forecasts")
    motion_hash = (motion_dir.parent / "checkpoint.sha256").read_text().strip()
    require(len(motion_hash) == 64 and all(c in "0123456789abcdef" for c in motion_hash),
            "invalid motion checkpoint digest")
    source = json.loads(trace.with_name("summary.json").read_bytes())
    require(prediction["trace_sha256"] == source["trace_sha256"], "action trajectory mismatch")
    training_hash = hashlib.sha256()
    episodes = defaultdict(list)
    with trace.open("rb") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == "train":
                training_hash.update(line)
            ep = episodes[row["episode"]]
            require(len(ep) == row["t"] and (not ep or ep[-1]["action"] == row["previous_action"]),
                    "action chain mismatch")
            ep.append(row)
    ordered = [r for name in sorted(episodes) for r in episodes[name]]
    train = [r for r in ordered if r["split"] == "train"]
    rows = [r for r in ordered if r["split"] == "test" and r["t"] > 0]
    seeds = {split: sorted({r["seed"] for r in ordered if r["split"] == split}) for split in ("test", "train")}
    identity = dict(training_sha256=training_hash.hexdigest(), training_seeds=seeds["train"],
                    training_transitions=len(train), xml_sha256=source["xml_sha256"],
                    policy_sha256=source["checkpoint_sha256"], control_dt=source["control_dt"],
                    joint_names=source["joint_names"])
    require(identity == prediction["identity"] == fit["identity"], "training transitions or environment changed")
    require(seeds == prediction["seeds"] and prediction["transitions"] == len(rows), "readout test split changed")
    selected = check_fit(train, fit)
    require(prediction["spec"] == selected, "misreported readout")
    index = {(r["episode"], r["t"]): i for i, r in enumerate(rows)}
    truth = labels(rows)
    pred = predict(train, rows, selected)
    pred = check_predictions(rows, prediction_dir, pred, prediction["predictions_sha256"])
    prior_rows = [episodes[r["episode"]][r["t"]-1] for r in rows]
    controls = {c["mode"]: predict(train, rows, c) for c in list(candidates())[:3]}
    controls.update(readout=pred, delayed=predict(train, prior_rows, selected))

    def stats(records):
        ids = [index[r["episode"], r["target"]] for r in records]
        target = truth[ids]
        estimates = {name: values[ids] for name, values in controls.items()}
        estimates["motion"] = np.asarray([r["probability"] + r["fz"] for r in records])
        scores = dict(windows=len(ids), contacts=int(target[:, :2].sum()))
        for name, values in estimates.items():
            e = values-target
            active = values[:, :2] >= .5
            scores[name] = dict(brier=float(np.mean(e[:, :2]**2)), force_mae_n=float(np.mean(abs(e[:, 2:]))),
                                misses=int(np.sum(~active & (target[:, :2] == 1))),
                                false_contacts=int(np.sum(active & (target[:, :2] == 0))))
        return scores

    groups = defaultdict(list)
    with motion.open() as f:
        for line in f:
            r = json.loads(line)
            groups[r["window"], r["stride"], r["step"]].append(r)
    cases = []
    for (window, stride, step), records in groups.items():
        case = dict(window=window, stride=stride, step=step, **stats(records))
        if window == step == 32:
            for key in ("seed", "terrain"):
                case["by_"+key] = {str(x): stats([r for r in records if r[key] == x])
                                   for x in sorted({r[key] for r in records})}
        cases.append(case)
    report = dict(schema="g1-action-comparison-v1", fit=fit, prediction=prediction,
                  motion_checkpoint_sha256=motion_hash, motion_forecast_sha256=digest(motion),
                  verified_endpoints=audit["endpoints"],
                  scope="Offline estimates from recorded feedback actions. Readout uses current and previous "
                        "actions only. Delayed uses the same frozen mapping one transition earlier. No change "
                        "to world-model states or physical wrenches. Stride-one 32-step windows overlap.",
                  cases=cases)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Verified", len(fit["choices"]), "choices,", len(rows), "actions,", audit["endpoints"], "endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "fit_dir", "prediction_dir", "motion_dir", "output"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
