#!/usr/bin/env python3
"""Independently rescore endpoint predictions against the original MuJoCo trace."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from struct import pack, unpack


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, key):
    if isinstance(b, dict):
        require(a.keys() == b.keys(), f"metric keys differ for {key}")
        for name, value in b.items():
            same(a[name], value, f"{key}/{name}")
    elif isinstance(b, (list, tuple)):
        require(len(a) == len(b), f"length differs for {key}")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{key}/{i}")
    elif isinstance(b, float):
        require(math.isfinite(a) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10), key)
    else:
        require(a == b, key)


def force_z(row):
    return [float(f[2]) for f in row["force"]]


def state_error(values, truth):
    require(len(values) == len(truth) == 32 and all(map(math.isfinite, values)), "invalid endpoint")
    errors = [(v - unpack("f", pack("f", t))[0]) ** 2 for v, t in zip(values, truth)]
    return dict(root=sum(errors[:3]), joints=mean(errors[3:]))


def metrics(rows, prior):
    def score(mode):
        tp = fp = tn = fn = 0
        errors, loaded, squares = [], [], []
        for row in rows:
            if mode == "train_only":
                predictions, forces = prior["probability"], prior["fz"]
            elif mode == "model":
                predictions, forces = row["probability"], row["fz"]
            else:
                predictions, forces = row["last_contact"], row["last_fz"]
            require(len(predictions) == len(forces) == 2, "wrong foot count")
            for i, actual in enumerate(row["labels"]):
                p = predictions[i]
                require(0 <= p <= 1 and math.isfinite(forces[i]), "invalid forecast")
                squares.append((actual - p) ** 2)
                errors.append(forces[i] - row["observed_fz"][i])
                if actual:
                    loaded.append(abs(errors[-1]))
                    tp += int(p >= 0.5)
                    fn += int(p < 0.5)
                else:
                    fp += int(p >= 0.5)
                    tn += int(p < 0.5)
        return dict(brier=mean(squares), accuracy=(tp + tn) / len(errors), tp=tp, fp=fp, tn=tn, fn=fn,
                    force_mae_n=mean(map(abs, errors)), force_bias_n=mean(errors),
                    loaded_force_mae_n=mean(loaded) if loaded else None)

    def rms(field):
        return dict(root_position_m=math.sqrt(mean(r[field]["root"] for r in rows)),
                    joint_rad=math.sqrt(mean(r[field]["joints"] for r in rows)))

    return dict(windows=len(rows), foot_observations=2 * len(rows),
                contacts=sum(sum(r["labels"]) for r in rows),
                model=score("model"), hold=score("hold"), train_only=score("train_only"),
                model_state=rms("predicted_error"), velocity_state=rms("velocity_error"))


def diagnose(train, episodes, by_group, info):
    """Compare predicted-state rollouts with state resets and recorded-action controls."""
    import numpy as np

    def features(row):
        return row["action"] + row["previous_action"]

    x = np.asarray([features(r) for r in train], dtype=np.float64)
    y = np.asarray([r["contact"] + force_z(r) for r in train], dtype=np.float64)
    center, scale = x.mean(axis=0), np.maximum(0.01, x.std(axis=0))
    z = (x - center) / scale
    # Match the standardized ridge penalty used in the world model. No
    # endpoint from an evaluation episode enters the normal equations.
    penalty = info["fit"]["ridge_penalty"]
    w = np.linalg.solve(z.T @ z + len(z) * penalty * np.eye(z.shape[1]), z.T @ y)
    bias = y.mean(axis=0)
    references = {(r["episode"], r["target"]): r for r in by_group[1, 1, 1]}
    action = {}
    for episode, t in references:
        raw = (np.asarray(features(episodes[episode][t])) - center) / scale @ w + bias
        action[episode, t] = (np.clip(raw[:2], 0, 1), np.maximum(raw[2:], 0))

    def score(items):
        if not items:
            return {"feet": 0}
        z = np.asarray(items)
        result = {"feet": len(z)}
        for key, offset in (("rollout", 0), ("observed_state", 2), ("recorded_actions", 4)):
            result[key] = {"brier": float(z[:, offset].mean()),
                           "force_mae_n": float(z[:, offset+1].mean())}
        result.update(contact_misses=int(z[:, 6].sum()), misses_above_4cm=int(z[:, 7].sum()),
                      misses_above_4cm_only_in_rollout=int(z[:, 8].sum()),
                      gap_mae_mm=float(z[:, 9].mean() * 1000))
        return result

    comparisons = []
    for (length, stride, step), rows in by_group.items():
        groups = defaultdict(list)
        for r in rows:
            key = (r["episode"], r["target"])
            reset = references[key]
            act_p, act_f = action[key]
            truth = episodes[key[0]][key[1]]
            for foot, label in enumerate(r["labels"]):
                previous = truth["previous_contact"][foot]
                phase = ("stance" if previous else "landing") if label else ("liftoff" if previous else "swing")
                f = r["observed_fz"][foot]
                p, q = r["probability"][foot], reset["probability"][foot]
                gap, observed_gap = r["gap_m"][foot], reset["gap_m"][foot]
                miss = label and p < 0.5
                errors = ((p - label) ** 2, abs(r["fz"][foot] - f),
                          (q - label) ** 2, abs(reset["fz"][foot] - f),
                          (act_p[foot] - label) ** 2, abs(act_f[foot] - f), miss,
                          miss and gap >= 0.04, miss and gap >= 0.04 > observed_gap, abs(gap-observed_gap))
                for group in ("all", phase, r["terrain"], "seed_" + str(r["seed"])):
                    groups[group].append(errors)
        comparison = {"window": length, "stride": stride, "step": step,
                      "all": score(groups["all"])}
        if length == 32 and stride == 1 and step in (8, 16, 32):
            comparison["by_phase"] = {s: score(groups[s]) for s in ("landing", "liftoff", "stance", "swing")}
            comparison["by_terrain"] = {s: score(groups[s]) for s in sorted({r["terrain"] for r in rows})}
            comparison["by_seed"] = {s: score(groups[s]) for s in sorted(groups) if s.startswith("seed_")}
        comparisons.append(comparison)
    return {"schema": "g1-tgi-contact-diagnostics-v1", "trace_sha256": info["trace_sha256"],
            "forecast_sha256": info["forecast_sha256"], "split": info["seeds"],
            "training_transitions": len(train), "ridge_penalty": penalty,
            "controls": {"observed_state": "One-step world model from the measured state at the endpoint action.",
                         "recorded_actions": "Training-only linear regression on current and previous recorded actions. Contact clipped to [0,1], vertical force clipped below at zero."},
            "scope": "Action-conditioned offline evaluation. Rolling windows overlap and contain feedback actions from the measured policy.",
            "comparisons": comparisons}


def verify_selection(info):
    method = info.get("method", {})
    if not method or method["kind"] == "measured transitions only":
        return
    require(method["steps"] == [1, 8, 32] and method["rollout_length"] == 32, "calibration horizons")
    seeds = set(info["seeds"]["train"])
    require(len(method["folds"]) == len(seeds), "missing training fold")
    require({f["validation_seed"] for f in method["folds"]} == seeds, "fold seed mismatch")
    for fold in method["folds"]:
        require(set(fold["training_seeds"]) == seeds - {fold["validation_seed"]}, "fold leakage")
        require(fold["training_episodes"] + fold["validation_episodes"] == info["fit"]["train_episodes"],
                "fold episode count")
    require(sum(f["windows"] for f in method["folds"]) == method["validation_windows"], "fold window count")
    require(method["clean_samples"] == info["fit"]["train_transitions"], "training size mismatch")
    reference = method["choices"][0]
    grid = [(0, 0)] + [(m, r) for m in (0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50) for r in (0.125, 0.25, 0.50)]
    require([(c["mass"], c["recovery"]) for c in method["choices"]] == grid, "candidate grid mismatch")
    for c in method["choices"]:
        ratios = [max(a, 1e-12) / max(b, 1e-12)
                  for k in ("root_rms_m", "joint_rms_rad", "brier", "force_mae_n")
                  for a, b in zip(c[k], reference[k])]
        require(len(ratios) == 12, "missing calibration metric")
        same(c["geometric_ratio"], math.exp(mean(map(math.log, ratios))), "selection criterion")
        require(c["eligible"] == (max(ratios[0], ratios[3]) <= 1.05), "incorrect short-horizon guard")
    best = min((c for c in method["choices"] if c["eligible"]), key=lambda c: c["geometric_ratio"])
    require(best == method["selected"], "incorrect model selection")


def verify(trace, report, forecasts, diagnostics=None):
    info = json.loads(report.read_bytes())
    verify_selection(info)
    source = json.loads(trace.with_name("summary.json").read_bytes())
    require(info["schema"] == "g1-tgi-heldout-contacts-v2", "report schema mismatch")
    require(info["xml_sha256"] == source["xml_sha256"], "robot mismatch")
    require(info["trace_sha256"] == source["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest(),
            "trajectory mismatch")
    require(info["forecast_sha256"] == hashlib.sha256(forecasts.read_bytes()).hexdigest(), "forecast mismatch")
    episodes = defaultdict(list)
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        history = episodes[row["episode"]]
        require(row["t"] == len(history), "step gap")
        if history:
            require(row["previous_contact"] == history[-1]["contact"], "broken contact chain")
        require([math.hypot(*f) > 1 for f in row["force"]] == row["contact"], "contact label mismatch")
        history.append(row)
    for entry in source["episodes"]:
        ep = episodes[entry["episode"]]
        require(len(ep) == entry["frames"] and all(
            all(r[k] == entry[k] for k in ("seed", "split", "terrain")) for r in ep), "episode mismatch")
    seeds = {k: sorted({e[0]["seed"] for e in episodes.values() if e[0]["split"] == k}) for k in ("train", "test")}
    require(seeds == info["seeds"] and set(seeds["train"]).isdisjoint(seeds["test"]), "seed leakage")
    train = [r for ep in episodes.values() for r in ep if r["split"] == "train"]
    test = {k: ep for k, ep in episodes.items() if ep[0]["split"] == "test"}
    require(info["fit"]["train_episodes"] == len(episodes) - len(test) and info["test_episodes"] == len(test) and
            info["fit"]["train_transitions"] == len(train) and info["test_transitions"] == sum(map(len, test.values())),
            "split counts differ")
    prior = dict(probability=[mean(float(r["contact"][f]) for r in train) for f in range(2)],
                 fz=[median(force_z(r)[f] for r in train) for f in range(2)])
    same(info["fit"]["prior"], prior, "training prior")
    schedule = [(1, 1, 1), (8, 8, 8)] + [(32, stride, step) for stride in (32, 1)
                                            for step in (1, 4, 8, 16, 32)]
    expected = {(episode, window, stride, origin, step) for episode, ep in test.items()
                for window, stride, step in schedule for origin in range(1, len(ep) - window + 1, stride)}
    by_group = defaultdict(list)
    for line in forecasts.read_text().splitlines():
        r = json.loads(line)
        episode, window, stride, start, step = (r[k] for k in ("episode", "window", "stride", "origin", "step"))
        key = (episode, window, stride, start, step)
        require(key in expected, f"duplicate, training or unexpected forecast {key}")
        expected.remove(key)
        prev, actual = test[episode][start-1], test[episode][start+step-1]
        require(r["target"] == actual["t"] and r["terrain"] == actual["terrain"] and
                r["seed"] == actual["seed"] and r["labels"] == actual["contact"] and
                r["last_contact"] == prev["contact"], "wrong transition")
        same(r["observed_fz"], force_z(actual), "target force")
        same(r["last_fz"], force_z(prev), "prior force")
        truth = actual["next_state"][:3] + actual["next_state"][7:36]
        for field, endpoint in (("predicted_error", "state_endpoint"), ("velocity_error", "velocity_endpoint")):
            same(r[field], state_error(r[endpoint], truth), field)
        require(len(r["gap_m"]) == 2 and all(math.isfinite(v) for v in r["gap_m"]), "invalid ground gap")
        for gap, p in zip(r["gap_m"], r["probability"]):
            bound = 1 / (1 + math.exp(min(700, (gap - 0.04) / 0.01)))
            require(p <= max(1e-5, bound) + 2e-6, "contact probability exceeds geometric gate")
        by_group[window, stride, step].append(r)
    require(not expected, "missing forecasts")
    require([(x["window"], x["stride"], x["step"]) for x in info["results"]] == schedule, "wrong schedule")
    for row in info["results"]:
        records = by_group[row["window"], row["stride"], row["step"]]
        same(row["duration_s"], source["control_dt"] * row["step"], "time step")
        same(row["combined"], metrics(records, prior), "overall")
        per_terrain = {t: metrics([r for r in records if r["terrain"] == t], prior)
                       for t in {r["terrain"] for r in records}}
        same(row["by_terrain"], per_terrain, "terrain")
    if diagnostics is not None:
        result = diagnose(train, episodes, by_group, info)
        with diagnostics.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return {"groups": len(schedule), "endpoints": sum(map(len, by_group.values())), "verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "report", "forecasts"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--diagnostics",type=Path,help="also write recorded-action and measured-state controls (requires NumPy)")
    print(json.dumps(verify(**vars(parser.parse_args()))))
