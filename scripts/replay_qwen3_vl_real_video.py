#!/usr/bin/env python3
"""Replay Chapter 167 with causal scale smoothing, using the archive or fresh traces."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from score_qwen3_vl_real_video import (
    calibrate, calibration, measure_pixels, score, to_pixels, unique,
)

ARCHIVE = Path(__file__).resolve().parents[1] / "benchmark_results/qwen3_vl_real_video/summary.json"
ARCHIVE_SHA256 = "1e8ee6fa4adb18ef14933bfb26d4863c814c79c1f6b7991c4e72ccdd32525ce1"


def predict(boxes, first_gt):
    """Yield predictions after initialization. No later ground truth is available here."""
    boxes = iter(boxes)
    fitted = calibration(next(boxes), first_gt)
    x, y, w, h = first_gt
    fixed = [x, y, x+w, y+h]
    scale = 1.0
    for box in boxes:
        adjusted = calibrate(box, fitted)
        result = dict(raw=to_pixels(box), fixed_first_gt=fixed, calibrated=adjusted,
                      fixed_size=None, aspect_locked=None, smoothed=None)
        if adjusted is None:
            # Do not carry a prediction across a miss or initialize from a later label.
            yield result
            continue
        left, top, right, bottom = adjusted
        cx, cy = (left+right)/2, (top+bottom)/2

        def resize(factor):
            return [max(0, cx-w*factor/2), max(0, cy-h*factor/2),
                    min(320, cx+w*factor/2), min(240, cy+h*factor/2)]

        # A change in just one dimension cannot change the template scale.
        observed = median((1.0, (right-left)/w, (bottom-top)/h))
        scale = (scale + observed) / 2
        result.update(fixed_size=resize(1.0), aspect_locked=resize(observed), smoothed=resize(scale))
        yield result


def evaluate(rows, *, frames=False):
    predictions = predict((r["box"] for r in rows), rows[0]["gt_xywh"])
    details = []
    for row, boxes in zip(rows[1:], predictions, strict=True):
        metrics = {}
        for method, box in boxes.items():
            iou, center = measure_pixels(box, row["gt_xywh"])
            metrics[method] = dict(box_pixels=box, iou=iou, center_error_pixels=center)
        details.append(dict(frame=row["frame"], methods=metrics))

    groups = {}
    for method in details[0]["methods"]:
        values = [d["methods"][method] for d in details]
        errors = [v["center_error_pixels"] for v in values]
        groups[method] = dict(
            mean_iou=sum(v["iou"] for v in values) / len(values),
            iou_ge_05=sum(v["iou"] >= .5 for v in values) / len(values),
            center_le_20=sum(e is not None and e <= 20 for e in errors) / len(values),
            valid=sum(e is not None for e in errors),
        )
    report = dict(evaluation_frames=len(details), initialization_available=rows[0]["box"] is not None,
                  groups=groups)
    if frames:
        report["frames"] = details
    return report


def replay(report, *, frames=False):
    results = {}
    for name, clip in report["results"].items():
        results[name] = {
            precision: dict(trace_sha256=mode["trace_sha256"], **evaluate(mode["frames"], frames=frames))
            for precision, mode in clip["modes"].items()
        }
    return dict(scale=report["scale"], model_sha256=report["model_sha256"], prompt=report["prompt"],
                first_frame_excluded=True, results=results)


def archived_scores():
    # Archived raw responses live outside the repository. Only replay the pinned report.
    data = ARCHIVE.read_text(encoding="utf-8")
    if hashlib.sha256(data.encode()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Chapter 167 archive differs")
    archive = json.loads(data, object_pairs_hook=unique)
    return [archive["original_input"], archive["upscaled_input"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, help="pinned OpenCV data for fresh scoring")
    parser.add_argument("trace_dir", nargs="?", type=Path, help="Julia traces at one input scale")
    parser.add_argument("--frames", action="store_true", help="include predictions and errors for each frame")
    args = parser.parse_args()
    if args.data_dir is None:
        reports = archived_scores()
        provenance = dict(archive_sha256=ARCHIVE_SHA256)
    elif args.trace_dir is None:
        parser.error("provide both DATA_DIR and TRACE_DIR or neither")
    else:
        reports = [score(args.data_dir, args.trace_dir)]
        provenance = dict(archive_sha256=None)
    result = dict(**provenance, runs=[replay(r, frames=args.frames) for r in reports])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
