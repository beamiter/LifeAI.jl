#!/usr/bin/env python3
"""Verify the archived trajectory, episode boundaries, and touchdown error from raw simulation data."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def terminal_outcome(state, start_x, terrain_profile):
    x, y, z, _, qx, qy, _ = state[:7]
    ground_z = 0.
    for edge, level in terrain_profile:
        if x >= edge:
            ground_z = level
    if z - ground_z < 0.35 or 1 - 2 * (qx*qx + qy*qy) < np.cos(np.deg2rad(70)):
        return "fall"
    if abs(y) > 1:
        return "outside_corridor"
    if x - start_x >= 2:
        return "complete"
    return None


def read_episodes(path):
    episodes, digest = defaultdict(list), hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            frame = json.loads(line)
            episodes[frame["episode"]].append(frame)
    return episodes, digest.hexdigest()


def verify(directory, training_reference=None):
    summary = json.loads((directory / "summary.json").read_text())
    episodes, checksum = read_episodes(directory / "trajectory.jsonl")
    if checksum != summary["trace_sha256"]:
        raise ValueError("trajectory checksum differs from report")
    test_seeds = summary.get("test_seeds", [4, 5])
    if (not isinstance(test_seeds, list) or not test_seeds
            or any(type(s) is not int or s < 4 for s in test_seeds)
            or len(set(test_seeds)) != len(test_seeds)):
        raise ValueError("invalid held-out seeds")
    expected = {f"{terrain}-{seed}" for terrain in ("flat", "steps", "drop")
                for seed in (*range(4), *test_seeds)}
    if set(episodes) != expected or {e["episode"] for e in summary["episodes"]} != expected or len(summary["episodes"]) != len(expected):
        raise ValueError("episode list differs from the training and held-out seeds")
    for e in summary["episodes"]:
        records = episodes[e["episode"]]
        if len(records) != e["frames"] or not 0 < len(records) <= summary["max_steps"]:
            raise ValueError("invalid episode length")
        errors, takeoffs = [], [None, None]
        for t, r in enumerate(records):
            if (r["t"] != t or r["split"] != ("test" if r["seed"] in test_seeds else "train")
                    or any(r[key] != e[key] for key in ("episode", "seed", "split", "terrain"))
                    or r["episode"] != f"{r['terrain']}-{r['seed']}"):
                raise ValueError("invalid frame index or split")
            if (len(r["state"]), len(r["next_state"]), len(r["action"]), len(r["previous_action"])) != (71, 71, 29, 29):
                raise ValueError("invalid G1 state or action width")
            if t and (r["state"] != records[t-1]["next_state"] or r["previous_action"] != records[t-1]["action"]
                      or r["previous_contact"] != records[t-1]["contact"]):
                raise ValueError(f"discontinuous trace at {e['episode']} tick {t}")
            if not np.array_equal(r["contact"], np.linalg.norm(r["force"], axis=1) > 1):
                raise ValueError("contact label disagrees with force")
            result = terminal_outcome(r["next_state"], records[0]["state"][0], summary["terrain_profiles"][r["terrain"]])
            if result is not None and t != len(records)-1:
                raise ValueError("recorded frames after a terminal state")
            for side in range(2):
                was, now = r["previous_contact"][side], r["contact"][side]
                if was and not now:
                    takeoffs[side] = t
                if now and not was and takeoffs[side] is not None:
                    start = takeoffs[side]
                    if t - start >= 2:
                        sample = records[start]
                        delta = np.array(r["next_ankle_positions_w"][side]) - sample["state"][:3]
                        w, x, y, z = sample["state"][3:7]
                        q_inv = np.array([-x, -y, -z])
                        local = delta + 2 * np.cross(q_inv, np.cross(q_inv, delta) + w * delta)
                        errors.append(np.linalg.norm(local[:2] - sample["footholds_b"][side]))
                    takeoffs[side] = None
        np.testing.assert_allclose(errors, e["placement_errors_m"], atol=1e-10)
        progress = records[-1]["next_state"][0] - records[0]["state"][0]
        np.testing.assert_allclose(progress, e["progress_m"], atol=1e-10)
        if e["outcome"] != (result or "timeout"):
            raise ValueError("reported outcome disagrees with final state")
        if e["outcome"] == "timeout" and len(records) != summary["max_steps"]:
            raise ValueError("timeout precedes final time")
    for terrain, stored in summary["results"].items():
        subset = [ep for ep in summary["episodes"] if ep["terrain"] == terrain]
        errors = [err for ep in subset for err in ep["placement_errors_m"]]
        counts = [len(subset), sum(e["outcome"] == "complete" for e in subset),
                  sum(e["outcome"] == "fall" for e in subset), len(errors)]
        if counts != [stored[k] for k in ("episodes", "completions", "falls", "observed_swings")]:
            raise ValueError("summary counts disagree with episodes")
        if errors:
            np.testing.assert_allclose(np.mean(errors), stored["mean_placement_error_m"])
        elif stored["mean_placement_error_m"] is not None:
            raise ValueError("undefined placement error must be null")
    if training_reference is not None:
        reference = json.loads((training_reference / "summary.json").read_text())
        rows, digest = read_episodes(training_reference / "trajectory.jsonl")
        if digest != reference["trace_sha256"]:
            raise ValueError("training reference checksum mismatch")
        for key in ("mujoco", "xml_sha256", "checkpoint_sha256", "physics_dt", "control_dt",
                    "joint_names", "terrain_profiles"):
            if summary[key] != reference[key]:
                raise ValueError(f"training reference mismatch for {key}")
        expected_train = {name for name, ep in rows.items() if ep[0]["split"] == "train"}
        actual_train = {name for name, ep in episodes.items() if ep[0]["split"] == "train"}
        if expected_train != actual_train or any(episodes[k] != rows[k] for k in expected_train):
            raise ValueError("training transitions have changed")
        previous_seeds = {ep[0]["seed"] for ep in rows.values()}
        if not previous_seeds.isdisjoint(test_seeds):
            raise ValueError("held-out seeds overlap the reference run")
    return len(episodes), sum(map(len, episodes.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--training-reference", type=Path,
                        help="require identical training records and new held-out seeds")
    args = parser.parse_args()
    n, steps = verify(args.directory, args.training_reference)
    print(f"Verified {n} episodes, {steps} contiguous transitions and their touchdown errors.")
