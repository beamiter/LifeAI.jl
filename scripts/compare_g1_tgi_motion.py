#!/usr/bin/env python3
"""Make a paired contact/pose report from two independently verified G1 runs."""
import argparse
import json
import tempfile
from pathlib import Path

from verify_g1_tgi_contacts import require, same, verify


def forecast_key(r):
    return (r["window"], r["stride"], r["episode"], r["origin"], r["step"])


def compare_origins(a, b):
    with a.open() as before, b.open() as after:
        count = 0
        for left, right in zip(before, after, strict=True):
            x, y = json.loads(left), json.loads(right)
            require(forecast_key(x) == forecast_key(y), "forecast origins differ")
            for field in ("labels", "observed_fz", "last_contact", "last_fz", "velocity_endpoint"):
                require(x[field] == y[field], f"different {field}")
            if x["step"] == 1:
                for field in ("probability", "fz", "gap_m"):
                    require(x[field] == y[field], f"first-step {field} changed")
            count += 1
        return count


def compare(trace, baseline, candidate, output):
    reports, controls = [], []
    with tempfile.TemporaryDirectory() as directory:
        for i, folder in enumerate((baseline, candidate)):
            metrics = folder / "contacts.json"
            diagnostics = Path(directory) / f"diagnostics-{i}.json"
            verify(trace, metrics, folder / "forecasts.jsonl", diagnostics)
            reports.append(json.loads(metrics.read_bytes()))
            controls.append(json.loads(diagnostics.read_bytes()))
    a, b = reports
    for field in ("xml_sha256", "trace_sha256", "seeds", "fit", "test_episodes", "test_transitions", "dt_s"):
        require(a[field] == b[field], f"different {field}")
    require("method" in b and "selected" in b["method"], "missing training-only selection")
    count = compare_origins(baseline / "forecasts.jsonl", candidate / "forecasts.jsonl")
    report = {key: a[key] for key in ("xml_sha256", "trace_sha256", "seeds", "fit", "test_episodes",
                                      "test_transitions", "dt_s")}
    report.update(schema="g1-tgi-motion-comparison-v1", paired_endpoints=count,
                  forecast_sha256=[r["forecast_sha256"] for r in reports], training=b["method"],
                  scope=controls[0]["scope"], controls=controls[0]["controls"], cases=[])

    def compact(stats):
        return dict(brier=stats["brier"], force_mae_n=stats["force_mae_n"])

    def paired_control(x, y):
        require(x["feet"] == y["feet"], "control denominator differs")
        same(x["recorded_actions"], y["recorded_actions"], "action control")
        same(x["observed_state"], y["observed_state"], "one-step wrench")
        return dict(feet=x["feet"], recorded_actions=x["recorded_actions"], observed_state=x["observed_state"],
                    before=x["rollout"], after=y["rollout"])

    for x, y, c, d in zip(a["results"], b["results"], controls[0]["comparisons"],
                           controls[1]["comparisons"], strict=True):
        case = {k: x[k] for k in ("step", "window", "stride", "duration_s")}
        for k in ("step", "window", "stride"):
            require(x[k] == y[k] == c[k] == d[k], "forecast horizons differ")
        stats = x["combined"]
        case.update(windows=stats["windows"], contacts=stats["contacts"], foot_observations=stats["foot_observations"],
                    hold=compact(stats["hold"]), train_only=compact(stats["train_only"]),
                    constant_velocity=stats["velocity_state"], recorded_actions=c["all"]["recorded_actions"],
                    observed_state=c["all"]["observed_state"])
        paired_control(c["all"], d["all"])
        for key, run, reference in (("before", x, c), ("after", y, d)):
            val = run["combined"]
            same(compact(val["model"]), reference["all"]["rollout"], "contact and force scores")
            case[key] = {**val["model_state"], **compact(val["model"]),
                         **{name: reference["all"][name] for name in
                            ("contact_misses", "misses_above_4cm", "misses_above_4cm_only_in_rollout", "gap_mae_mm")}}
        if x["window"] == 32 and x["stride"] == 1 and x["step"] == 32:
            for group in ("by_phase", "by_terrain", "by_seed"):
                case[group] = {k: paired_control(v, d[group][k]) for k, v in c[group].items()}
        report["cases"].append(case)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    print("Verified paired endpoints", compare(**vars(parser.parse_args())))
