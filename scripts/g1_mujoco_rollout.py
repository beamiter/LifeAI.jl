#!/usr/bin/env python3
"""Run the LifeAI Watch Your Step actor in headless floating-base G1 MuJoCo dynamics."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


DT = 0.005
SUBSTEPS = 4
TERRAINS = ("flat", "steps", "drop")
# (left edge along x, world height). The drop begins on a platform.
PROFILES = {"flat": (), "steps": ((0.50, 0.04), (0.85, 0.08), (1.20, 0.12)), "drop": ((0.65, -0.08),)}
SCAN_X, SCAN_Y = np.meshgrid(np.linspace(-0.8, 0.8, 33), np.linspace(-0.5, 0.5, 21))


def height(terrain, x):
    z = np.zeros_like(x, dtype=float)
    for edge, level in PROFILES[terrain]:
        z = np.where(x >= edge, level, z)
    return z


def motor_parameters(name):
    # G1 motor reflected armature and effort limit from fpm/assets/__init__.py.
    if "hip_roll" in name or "knee" in name:
        return 0.025101925, 139.
    if "hip_pitch" in name or "hip_yaw" in name or "waist_yaw" in name:
        return 0.010177520, 88.
    if "ankle" in name or name.startswith("waist"):
        return 2 * 0.003609725, 50.
    if "wrist_pitch" in name or "wrist_yaw" in name:
        return 0.00425, 5.
    if "shoulder" in name or "elbow" in name or "wrist_roll" in name:
        return 0.003609725, 25.
    raise ValueError(f"unrecognized hinge {name}")


def terrain_model(xml, terrain):
    root = ET.parse(xml).getroot()
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(DT))
    option.set("integrator", "implicitfast")
    world = root.find("worldbody")
    floor = -0.08 if terrain == "drop" else 0.
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                  pos=f"0 0 {floor}", friction="0.75 0.005 0.0001")
    if terrain == "steps":
        segments = [(0.50, 0.85, 0.04), (0.85, 1.20, 0.08), (1.20, 20., 0.12)]
    elif terrain == "drop":
        segments = [(-20., 0.65, 0.)]
    else:
        segments = []
    for idx, (start, stop, top) in enumerate(segments):
        half = (top - floor) / 2
        ET.SubElement(world, "geom", name=f"terrain_{idx}", type="box",
                      pos=f"{(start + stop) / 2} 0 {floor + half}", size=f"{(stop-start)/2} 10 {half}",
                      friction="0.75 0.005 0.0001")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if model.nq != 36 or model.nv != 35 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("expected a floating-base G1 with 29 hinge joints")
    return model


def dump_record(stream, value):
    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def policy_frame(model, d, joint_ids, command, previous_action, terrain):
    pelvis = model.body("pelvis").id
    torso = model.body("torso_link").id
    rotation = d.xmat[pelvis].reshape(3, 3)
    sensor_rotation = d.xmat[torso].reshape(3, 3)
    yaw = math.atan2(sensor_rotation[1, 0], sensor_rotation[0, 0])
    world_x = d.xpos[torso, 0] + np.cos(yaw) * SCAN_X - np.sin(yaw) * SCAN_Y
    return dict(v_b=(rotation.T @ d.qvel[:3]).tolist(), w_b=d.qvel[3:6].tolist(),
                gravity_b=(-rotation[2]).tolist(), command=command.tolist(),
                joint_position=d.qpos[model.jnt_qposadr[joint_ids]].tolist(),
                joint_velocity=d.qvel[model.jnt_dofadr[joint_ids]].tolist(),
                previous_action=previous_action.tolist(), ray_height=height(terrain, world_x).ravel().tolist(),
                pelvis_p=d.xpos[pelvis].tolist(), pelvis_q=d.xquat[pelvis].tolist(),
                sensor_p=d.xpos[torso].tolist(), sensor_q=d.xquat[torso].tolist())


def generalized_state(d):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, d.qpos[3:7])
    return np.r_[d.qpos, d.qvel[:3], rotation.reshape(3, 3) @ d.qvel[3:6], d.qvel[6:]].tolist()


def foot_forces(model, d, feet):
    forces = np.zeros((2, 3))
    wrench = np.empty(6)
    for idx, contact in enumerate(d.contact):
        b1, b2 = model.geom_bodyid[contact.geom]
        if b1 != 0 and b2 != 0:
            continue
        body = b2 if b1 == 0 else b1
        if body in feet:
            mujoco.mj_contactForce(model, d, idx, wrench)
            # Contact basis vectors are rows. Positive normal force acts on geom2.
            forces[feet.index(body)] += (1 if b1 == 0 else -1) * contact.frame.reshape(3, 3).T @ wrench[:3]
    return forces


def episode(xml, terrain, seed, worker, metadata, trace, max_steps):
    model = terrain_model(xml, terrain)
    d = mujoco.MjData(model)
    names = metadata["joint_names"]
    joint_ids = np.array([model.joint(n).id for n in names])
    if not np.array_equal(model.jnt_qposadr[joint_ids], np.arange(7, 36)):
        raise ValueError("Julia skeleton and MuJoCo hinge order differ")
    dofs = model.jnt_dofadr[joint_ids]
    armature, effort = np.array([motor_parameters(n) for n in names]).T
    model.dof_armature[dofs] = armature
    freq = 2 * np.pi * 10
    kp, kd = armature * freq**2, 4 * armature * freq
    d.qpos[7:] = metadata["neutral_position"]
    rng = np.random.default_rng(seed)
    d.qpos[:3] = [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.80]
    yaw = rng.uniform(-0.04, 0.04)
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    speed = rng.uniform(0.6, 0.85)
    command = np.array([speed, 0., 0.])
    start_x = d.qpos[0]
    mujoco.mj_forward(model, d)
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    previous_action = np.zeros(29)
    forces = foot_forces(model, d, feet)
    contacts = np.linalg.norm(forces, axis=1) > 1
    swings = [None, None]
    errors = []
    episode_id = f"{terrain}-{seed}"
    split = "train" if seed < 4 else "test"
    outcome = "timeout"
    for t in range(max_steps):
        state = generalized_state(d)
        frame = policy_frame(model, d, joint_ids, command, previous_action, terrain)
        dump_record(worker.stdin, frame)
        worker.stdin.flush()
        row = worker.stdout.readline()
        if not row:
            raise RuntimeError(f"Julia policy stopped at {episode_id}, frame {t}")
        result = json.loads(row)
        action = np.asarray(result["action"])
        target = np.asarray(result["target"])
        pelvis_p = d.qpos[:3].copy()
        pelvis_R = d.xmat[model.body("pelvis").id].reshape(3, 3).copy()
        predictions = np.asarray(result["footholds"]).reshape(2, 2)
        for _ in range(SUBSTEPS):
            d.qfrc_applied[dofs] = np.clip(kp * (target - d.qpos[7:]) - kd * d.qvel[dofs], -effort, effort)
            mujoco.mj_step(model, d)
        mujoco.mj_forward(model, d)  # terminal contacts/poses paired with the integrated state
        forces = foot_forces(model, d, feet)
        next_contacts = np.linalg.norm(forces, axis=1) > 1
        for foot in range(2):
            if contacts[foot] and not next_contacts[foot]:
                swings[foot] = (t, predictions[foot], pelvis_p, pelvis_R)
            if not contacts[foot] and next_contacts[foot] and swings[foot] is not None:
                takeoff, prediction, origin, rotation = swings[foot]
                if t - takeoff >= 2:
                    # WYS supervised footholds are the ankle-roll body origins.
                    observed = (rotation.T @ (d.xpos[feet[foot]] - origin))[:2]
                    errors.append(float(np.linalg.norm(prediction - observed)))
                swings[foot] = None
        dump_record(trace, dict(episode=episode_id, terrain=terrain, split=split, seed=seed, t=t,
                                state=state, next_state=generalized_state(d), action=action.tolist(),
                                previous_action=previous_action.tolist(), command=command.tolist(),
                                footholds_b=predictions.tolist(), next_ankle_positions_w=d.xpos[feet].tolist(),
                                previous_contact=contacts.tolist(), force=forces.tolist(), contact=next_contacts.tolist()))
        previous_action = action
        contacts = next_contacts
        x, y, z = d.qpos[:3]
        if z - height(terrain, x) < 0.35 or d.xmat[model.body("pelvis").id, 8] < np.cos(np.deg2rad(70)):
            outcome = "fall"
            break
        if abs(y) > 1:
            outcome = "outside_corridor"
            break
        if x - start_x >= 2:
            outcome = "complete"
            break
    return dict(episode=episode_id, terrain=terrain, split=split, seed=seed, outcome=outcome,
                frames=t + 1, progress_m=float(d.qpos[0] - start_x), command_m_s=float(speed),
                observed_swings=len(errors), placement_errors_m=errors)


def summarize(episodes):
    table = {}
    for terrain in TERRAINS:
        subset = [e for e in episodes if e["terrain"] == terrain]
        errors = [error for e in subset for error in e["placement_errors_m"]]
        table[terrain] = dict(episodes=len(subset), completions=sum(e["outcome"] == "complete" for e in subset),
                              falls=sum(e["outcome"] == "fall" for e in subset), observed_swings=len(errors),
                              mean_placement_error_m=float(np.mean(errors)) if errors else None)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[4, 5],
                        help="held-out seeds per terrain, disjoint from training seeds 0 through 3")
    args = parser.parse_args()
    if min(args.test_seeds) < 4 or len(set(args.test_seeds)) != len(args.test_seeds):
        parser.error("--test-seeds must be unique integers of at least 4")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    repo = Path(__file__).resolve().parents[1]
    args.outdir.mkdir(parents=True, exist_ok=True)
    trace_path = args.outdir / "trajectory.jsonl"
    summary_path = args.outdir / "summary.json"
    if trace_path.exists() or summary_path.exists():
        parser.error("use a new output directory for this run")
    episodes = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
    with subprocess.Popen([args.julia, "--startup-file=no", "-O1", f"--project={repo}",
                           str(repo / "scripts/g1_rollout_policy.jl"), str(args.checkpoint), str(args.xml)],
                          text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as worker:
        try:
            metadata = json.loads(worker.stdout.readline())
            with trace_path.open("x") as trace:
                for terrain in TERRAINS:
                    for seed in (*range(4), *args.test_seeds):
                        e = episode(args.xml, terrain, seed, worker, metadata, trace, args.max_steps)
                        episodes.append(e)
                        trace.flush()
                        print(e["episode"], e["outcome"], e["frames"], e["progress_m"], flush=True)
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Julia policy worker failed")
    def sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    summary = dict(mujoco=mujoco.__version__, xml_sha256=sha256(args.xml), checkpoint_sha256=sha256(args.checkpoint),
                   trace_sha256=sha256(trace_path), physics_dt=DT, control_dt=DT * SUBSTEPS, max_steps=args.max_steps,
                   joint_names=metadata["joint_names"], terrain_profiles=PROFILES, results=summarize(episodes), episodes=episodes,
                   foot_error_definition="at lift-off to next measured same-foot ankle origin, pelvis-frame XY, swing >= 2 ticks",
                   completion_definition="2 m forward within 1 m of centerline before falling or timing out")
    if args.test_seeds != [4, 5]:
        # Preserve the historical report format for the original six seeds.
        summary["test_seeds"] = args.test_seeds
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
