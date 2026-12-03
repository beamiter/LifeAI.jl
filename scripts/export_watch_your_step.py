#!/usr/bin/env python3
"""Convert the official G1 demonstration to LifeAI safetensors on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors.torch import save_file
import torch
import torch.nn.functional as F


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layers(state, indices, source, destination):
    return {
        f"{destination}.{layer}.{kind}": state[f"{source}.{index}.{kind}"].detach().float().contiguous()
        for layer, index in enumerate(indices)
        for kind in ("weight", "bias")
    }


def quat_apply(q, v):
    axis = q[1:].expand_as(v)
    delta = 2 * torch.cross(axis, v, dim=-1)
    return v + q[0] * delta + torch.cross(axis, delta, dim=-1)


def upstream_scan(feet, hits, root, root_q, sensor, sensor_q):
    points = torch.cat((feet.reshape(2, 2), torch.zeros(2, 1)), dim=1)
    world = root + quat_apply(root_q, points)
    inverse = sensor_q * torch.tensor([1.0, -1.0, -1.0, -1.0]) / sensor_q.square().sum().clamp_min(1e-9)
    frame = quat_apply(inverse, world - sensor)
    height = sensor[2] - torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0) - 0.5
    offsets = torch.arange(-3, 4)
    dx, dy = torch.meshgrid(offsets, offsets, indexing="ij")
    features = []
    for foot in range(2):
        x = ((frame[foot, 0] + 0.8) / 0.05).round().long()
        y = ((frame[foot, 1] + 0.5) / 0.05).round().long()
        indices = (y + dy.flatten()).clamp(0, 20) * 33 + (x + dx.flatten()).clamp(0, 32)
        features.extend((feet.reshape(2, 2)[foot], height[indices]))
    return torch.cat(features)


def oracle_frames(foot_model, tensors):
    rng = torch.Generator().manual_seed(261029612)
    frames = []
    for index in range(6):
        state = torch.randn(70, generator=rng) * 0.18
        state[6:9] = torch.tensor([0.015 * index, -0.01, -1.0])
        state[9:12] = torch.tensor([0.45, -0.03 * index, 0.07])
        last_action = torch.randn(29, generator=rng) * 0.35
        last_action[index] = -12 if index % 2 else 12
        root = torch.tensor([0.2, -0.3, 0.79])
        sensor = root + torch.tensor([0.03 * index, -0.02, 0.8])
        angle = index * 0.17
        root_q = torch.tensor([math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0])
        sensor_q = torch.tensor([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])
        hits = torch.rand(33 * 21, generator=rng) * 0.4
        feet = foot_model(state.unsqueeze(0))[0]
        scan = upstream_scan(feet, hits, root, root_q, sensor, sensor_q)
        obs = torch.cat((state[:3], state[3:6] * 0.2, state[6:41], state[41:] * 0.05,
                         last_action.clamp(-10, 10), scan.clamp(-1, 1)))
        action = obs
        for layer in range(4):
            base = f"actor.dense.{layer}"
            action = F.linear(action, tensors[f"{base}.weight"], tensors[f"{base}.bias"])
            if layer < 3:
                action = F.elu(action)
        frames.append({
            "system_state": state.tolist(), "last_action": last_action.tolist(),
            "ray_hit_z_w": hits.tolist(), "root_pos_w": root.tolist(), "root_quat_w": root_q.tolist(),
            "sensor_pos_w": sensor.tolist(), "sensor_quat_w": sensor_q.tolist(),
            "expected": {"footholds": feet.tolist(), "scan": scan.tolist(),
                         "observation": obs.tolist(), "action": action.tolist()},
        })
    return {"frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foot_model", type=Path, help="Trusted upstream TorchScript FPM checkpoint")
    parser.add_argument("actor_checkpoint", type=Path, help="Upstream RSL-RL G1 demonstration checkpoint")
    parser.add_argument("output", type=Path)
    parser.add_argument("--oracle", type=Path, help="Optionally export deterministic PyTorch parity inputs and outputs")
    args = parser.parse_args()

    torch.set_num_threads(1)
    foot_model = torch.jit.load(str(args.foot_model), map_location="cpu").eval()
    fpm_state = foot_model.state_dict()
    actor_state = torch.load(args.actor_checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    tensors = {
        "predictor.input_mean": fpm_state["in_mean"].float().contiguous(),
        "predictor.input_std": fpm_state["in_std"].float().contiguous(),
        **layers(fpm_state, (0, 3, 6), "model.net", "predictor.dense"),
        **layers(fpm_state, (1, 4), "model.net", "predictor.norm"),
        **layers(actor_state, (0, 2, 4, 6), "actor", "actor.dense"),
    }
    if tensors["predictor.dense.0.weight"].shape != (128, 70) or tensors["predictor.dense.2.weight"].shape != (4, 128):
        raise ValueError("expected the official G1 foot predictor architecture")
    if tensors["actor.dense.0.weight"].shape != (512, 201) or tensors["actor.dense.3.weight"].shape != (29, 128):
        raise ValueError("expected the official 201-input, 29-action G1 demonstration actor")
    save_file(tensors, args.output, metadata={
        "architecture": "watch-your-step-g1", "foot_model_sha256": sha256(args.foot_model),
        "actor_checkpoint_sha256": sha256(args.actor_checkpoint),
    })
    if args.oracle:
        with torch.inference_mode():
            args.oracle.write_text(json.dumps(oracle_frames(foot_model, tensors)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
