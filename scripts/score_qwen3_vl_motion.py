#!/usr/bin/env python3
"""Independently score the four single-object Chapter 162 clips, after inference."""
import argparse
import hashlib
import json
from math import hypot
from pathlib import Path
from statistics import mean, median

CLIPS = {"square.mp4": "original_1", "still_1.mp4": "still_1",
         "slow_1.mp4": "slow_1", "fast_1.mp4": "fast_1"}
INDICES = [(i * 255 + 15) // 31 for i in range(32)]
MAX_GAP = max(b - a for a, b in zip(INDICES, INDICES[1:]))


def truth(key, t):
    if key == "original_1":
        x = 4 + abs(t % 200 - 100)
        y = 4 + abs(2 * t % 136 - 68)
    else:
        speed = {"still_1": 0, "slow_1": 1, "fast_1": 5}[key]
        x, y = 4 + abs((speed * t + 37) % 200 - 100), 39
    # The Julia fixture uses one-based pixels. Bounds here are pixel edges.
    return (x - 1, y - 1, x + 19, y + 19)


def turns(indices, values, threshold):
    direction, initial, peak, anchor = 0, 0, indices[0], values[0]
    events = []
    for frame, value in zip(indices, values):
        change = value - anchor
        if not direction:
            if abs(change) < threshold:
                continue
            initial = direction = 1 if change > 0 else -1
        elif change * direction <= -threshold:
            events.append(peak)
            direction = -direction
        elif change * direction <= 0:
            continue
        peak, anchor = frame, value
    return {"initial": initial, "turns": events}


def match_events(predicted, expected):
    # Ordered one-to-one matches, requiring the same incoming direction.
    remaining = {frame: expected["initial"] * (-1)**i for i, frame in enumerate(expected["turns"])}
    pairs = []
    for i, frame in enumerate(predicted["turns"]):
        direction = predicted["initial"] * (-1)**i
        options = [t for t, sign in remaining.items()
                   if direction == sign and abs(t - frame) <= MAX_GAP
                   and (not pairs or pairs[-1][0] < t)]
        if options:
            target = min(options, key=lambda t: abs(t - frame))
            pairs.append((target, frame))
            del remaining[target]
    return dict(expected=expected, predicted=predicted, matched=len(pairs),
                missed=len(remaining), extra=len(predicted["turns"]) - len(pairs),
                signed_frame_errors=[b - a for a, b in pairs])


def center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def box_iou(a, b):
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / (area(a) + area(b) - intersection)


def score(file, key, clip_digest):
    report = json.loads(file.read_text())
    if not report["complete"] or report["clip_sha256"] != clip_digest:
        raise ValueError(f"incomplete or mismatched clip {key}")
    if (report["source_fps"], report["total_frames"], report["threshold"]) != (8, 256, 120):
        raise ValueError(f"unexpected clip settings for {key}")
    frames = report["records"]
    if [r["frame"] for r in frames] != INDICES:
        raise ValueError(f"wrong sample positions in {key}")
    boxes, distances, ious = [], [], []
    for row in frames:
        payload = row["raw"].strip()
        if payload.startswith("```") and payload.endswith("```"):
            payload = payload.split("\n", 1)[1][:-3]
        parsed = json.loads(payload)
        if isinstance(parsed, list):
            parsed, = parsed
        box = parsed["bbox_2d"]
        if box != row["box"] or not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            raise ValueError("invalid model box")
        boxes.append(box)
        pixels = [v * scale / 1000 for v, scale in zip(box, (128, 96, 128, 96))]
        expected = truth(key, row["frame"])
        distances.append(hypot(*(center(pixels, i) - center(expected, i) for i in (0, 1))))
        ious.append(box_iou(pixels, expected))
    axes = {}
    for axis, name, scale in [(0, "horizontal", 128), (1, "vertical", 96)]:
        track = turns(INDICES, [center(b, axis) for b in boxes], 120)
        if track != report[name]:
            raise ValueError("motion result does not match the raw boxes")
        expected = turns(range(256), [1000 * center(truth(key, t), axis) / scale for t in range(256)], 120)
        axes[name] = match_events(track, expected)
    return dict(clip_sha256=clip_digest, trace_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                frames=len(boxes), min_iou=min(ious), mean_iou=mean(ious),
                median_center_error_px=median(distances), max_center_error_px=max(distances), **axes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track_dir", type=Path)
    parser.add_argument("pair_report", type=Path)
    args = parser.parse_args()
    clips = json.loads(args.pair_report.read_text())["clips"]
    results = {key: score(args.track_dir / f"{filename}.json", key, clips[key])
               for filename, key in CLIPS.items()}
    print(json.dumps(dict(threshold=120, max_frame_error=MAX_GAP, source_fps=8,
                          sampled_indices=INDICES, results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
