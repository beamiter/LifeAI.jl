"""Independent standard-library scoring of frozen Chapter 167 OTB clips."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

FROZEN = {
    "david": (300, 770, "4bbe69b7d097379af4d7ad128f02692820dc57a6d8275ea2b9e7eef4399a3e61",
              "8e46f079b39f7877f9650bcf2fc42879b03f22d77ef832ca1d3e1ed258269588",
              "b66f1b8ec8fd2dedf1ebde197323da0d23249eab95778aaa42fad7d8ac78c713"),
    "faceocc2": (1, 812, "5ffedeca4fb3acfd65e6f6aa71f016f748628727be1e24914fde2198b42089c5",
                 "7d7b2dc7251e20fbb2fedfc36356ffbc7146ce59f49c21dfe251b8714b87ab88",
                 "dbdba70a8b3188609292b5291d8409378baaff50df9340c340aa44adee88b42c"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def parse_box(raw):
    if not isinstance(raw, str) or len(raw.encode()) > 2048:
        raise ValueError("invalid response")
    payload = raw.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", payload, re.I | re.S)
    if fence:
        payload = fence[1]
    def bad_constant(value):
        raise ValueError("invalid JSON constant")
    entry = json.loads(payload, object_pairs_hook=unique, parse_constant=bad_constant)
    if isinstance(entry, list) and len(entry) == 1:
        entry = entry[0]
    if not isinstance(entry, dict) or set(entry) - {"label", "bbox_2d"}:
        raise ValueError("expected one grounding object")
    if "label" in entry and (not isinstance(entry["label"], str) or not entry["label"].strip()):
        raise ValueError("invalid label")
    b = entry.get("bbox_2d")
    if not isinstance(b, list) or len(b) != 4 or any(type(v) is not int for v in b):
        raise ValueError("invalid coordinates")
    if not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000):
        raise ValueError("invalid corners")
    return b


def measure(box, gt):
    if box is None:
        return 0.0, None
    return measure_pixels(to_pixels(box), gt)


def to_pixels(box):
    return None if box is None else [box[0]*.320, box[1]*.240, box[2]*.320, box[3]*.240]


def measure_pixels(a, gt):
    if a is None:
        return 0.0, None
    x, y, w, h = gt
    intersection = max(0, min(a[2], x+w)-max(a[0], x)) * max(0, min(a[3], y+h)-max(a[1], y))
    union = (a[2]-a[0])*(a[3]-a[1])+w*h-intersection
    center = math.hypot((a[0]+a[2])/2-x-w/2, (a[1]+a[3])/2-y-h/2)
    return intersection / union, center



def calibration(prediction, gt):
    if prediction is None:
        return None
    a = to_pixels(prediction)
    pw, ph = a[2]-a[0], a[3]-a[1]
    x, y, w, h = gt
    return dict(width_ratio=w/pw, height_ratio=h/ph,
                center_dx=(x+w/2-(a[0]+a[2])/2)/pw,
                center_dy=(y+h/2-(a[1]+a[3])/2)/ph)


def calibrate(prediction, fitted):
    if prediction is None or fitted is None:
        return None
    a = to_pixels(prediction)
    pw, ph = a[2]-a[0], a[3]-a[1]
    cx = (a[0]+a[2])/2 + fitted["center_dx"]*pw
    cy = (a[1]+a[3])/2 + fitted["center_dy"]*ph
    w, h = pw*fitted["width_ratio"], ph*fitted["height_ratio"]
    clipped = [max(0, cx-w/2), max(0, cy-h/2), min(320, cx+w/2), min(240, cy+h/2)]
    # A fitted offset can move the entire prediction outside the image.
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def first_frame_control(details):
    fitted = calibration(details[0]["box"], details[0]["gt_xywh"])
    x,y,w,h = details[0]["gt_xywh"]
    fixed = [x,y,x+w,y+h]
    rows = []
    for row in details[1:]:
        adjusted = calibrate(row["box"], fitted)
        iou, center = measure_pixels(adjusted, row["gt_xywh"])
        fixed_iou, fixed_center = measure_pixels(fixed, row["gt_xywh"])
        rows.append(dict(frame=row["frame"], calibrated_box_pixels=adjusted,
            calibrated_iou=iou, calibrated_center_error_pixels=center,
            uncalibrated_iou=row["iou"], uncalibrated_center_error_pixels=row["center_error_pixels"],
            fixed_first_gt_iou=fixed_iou, fixed_first_gt_center_error_pixels=fixed_center))
    groups = {}
    for name in ("uncalibrated", "calibrated", "fixed_first_gt"):
        groups[name] = dict(mean_iou=sum(r[name+"_iou"] for r in rows)/len(rows),
            iou_ge_05=sum(r[name+"_iou"]>=.5 for r in rows)/len(rows),
            center_le_20=sum(r[name+"_center_error_pixels"] is not None and
                             r[name+"_center_error_pixels"]<=20 for r in rows)/len(rows))
    return dict(first_frame_excluded=True, evaluation_frames=len(rows),
                initialization_available=fitted is not None, calibration=fitted,
                groups=groups, frames=rows)


def score(data_dir, trace_dir):
    reports = {}
    directory_contract = None
    for name, (start, total, clip_hash, gt_hash, yaml_hash) in FROZEN.items():
        folder = data_dir / name
        for path, expected in ((folder / (name+".webm"), clip_hash),
                               (folder / "gt.txt", gt_hash), (folder / (name+".yml"), yaml_hash)):
            if digest(path) != expected:
                raise ValueError("frozen asset differs: " + str(path))
        gt = [list(map(float, re.split(r"[,\s]+", line.strip())))
              for line in (folder / "gt.txt").read_text().splitlines() if line.strip()]
        if len(gt) != total-start+1 or any(len(b) != 4 or b[2] <= 0 or b[3] <= 0 for b in gt):
            raise ValueError("annotation count or geometry differs")
        indices = [math.floor(i*(len(gt)-1)/31 + .5) for i in range(32)]
        expected_frames = [start-1+i for i in indices]
        modes = {}
        for precision in ("bf16", "mixed"):
            path = trace_dir / (name+"-"+precision+".json")
            trace = json.loads(path.read_text(), object_pairs_hook=unique)
            if (trace["name"], trace["precision"], trace["clip_sha256"],
                trace["total_frames"], trace["width"], trace["height"]) != (name,precision,clip_hash,total,320,240):
                raise ValueError("trace provenance differs")
            if type(trace["source_fps"]) not in (float,int) or trace["source_fps"] != 25:
                raise ValueError("invalid source FPS")
            scale = trace.get("scale", 1)
            if type(scale) is not int or scale not in (1,2):
                raise ValueError("expected scale 1 or 2")
            model_hash, prompt = trace.get("model_sha256"), trace.get("prompt")
            if not isinstance(model_hash,str) or re.fullmatch("[0-9a-f]{64}",model_hash) is None or not isinstance(prompt,str) or not prompt:
                raise ValueError("missing model hash or prompt")
            contract = (scale, model_hash, prompt)
            if directory_contract is None:
                directory_contract = contract
            if directory_contract != contract:
                raise ValueError("directory scale, model or prompt differs")
            records = {}
            for record in trace["records"]:
                frame = record["frame"]
                if type(frame) is not int or frame not in expected_frames or frame in records:
                    raise ValueError("unexpected or duplicate frame")
                try:
                    parsed = parse_box(record["raw"])
                except (ValueError, TypeError):
                    parsed = None
                if (record["box"] is not None and (not isinstance(record["box"], list) or
                        len(record["box"]) != 4 or any(type(v) is not int for v in record["box"]))) or record["box"] != parsed:
                    raise ValueError("raw response and parsed bbox disagree")
                records[frame] = parsed
            details = []
            for frame, index in zip(expected_frames, indices):
                box = records.get(frame)
                iou, center = measure(box, gt[index])
                details.append(dict(frame=frame, annotation_index=index, gt_xywh=gt[index], box=box,
                                    missing=frame not in records, valid=box is not None, iou=iou,
                                    center_error_pixels=center, iou_ge_05=iou>=.5,
                                    center_le_20=center is not None and center<=20))
            modes[precision] = dict(trace_sha256=digest(path), mean_iou=sum(d["iou"] for d in details)/32,
                iou_ge_05=sum(d["iou_ge_05"] for d in details)/32,
                center_le_20=sum(d["center_le_20"] for d in details)/32,
                valid=sum(d["valid"] for d in details), invalid=sum(not d["valid"] for d in details),
                missing=sum(d["missing"] for d in details), frames=details,
                first_frame_initialized=first_frame_control(details))
        reports[name] = dict(clip_sha256=clip_hash, gt_sha256=gt_hash, yaml_sha256=yaml_hash,
            modes=modes, mixed_minus_bf16={key:modes["mixed"][key]-modes["bf16"][key]
                                        for key in ("mean_iou","iou_ge_05","center_le_20")})
    return dict(scale=directory_contract[0], model_sha256=directory_contract[1], prompt=directory_contract[2],
                samples_per_clip=32, normalized_box_extent=1000,
                missing_scores_zero=True, results=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("trace_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.data_dir, args.trace_dir), indent=2, allow_nan=False))
