#!/usr/bin/env python3
"""Independently audit unordered detections and score Chapter 165 identities."""
import argparse
import hashlib
import json
import re
from math import hypot
from pathlib import Path
from statistics import mean
from score_qwen3_vl_motion import INDICES, MAX_GAP, center, box_iou, turns, match_events

CLIPS = {f'{key}_2.mp4': f'{key}_2' for key in ('still', 'slow', 'fast', 'opposite')}


def strict_json(payload):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    return json.loads(payload, object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def parse_boxes(raw):
    if not isinstance(raw, str) or len(raw.encode()) > 32768:
        raise ValueError('invalid response')
    text = raw.strip()
    fenced = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', text, re.I | re.S)
    parsed = strict_json(fenced.group(1) if fenced else text)
    entries = parsed if isinstance(parsed, list) else [parsed]
    if len(entries) != 2:
        raise ValueError('expected two boxes')
    boxes = []
    for item in entries:
        if not isinstance(item, dict) or set(item) - {'bbox_2d', 'label'}:
            raise ValueError('unexpected fields')
        if 'label' in item and (not isinstance(item['label'], str) or not item['label'].strip()):
            raise ValueError('invalid label')
        box = item.get('bbox_2d')
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError('invalid box type')
        if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            raise ValueError('invalid bounds')
        boxes.append(box)
    if boxes[0] == boxes[1]:
        raise ValueError('duplicate boxes')
    return boxes


def maybe_boxes(raw):
    try:
        return parse_boxes(raw)
    except (ValueError, TypeError):
        return None


def association(detections):
    tracks = [[], []]
    swapped, margins = [], []
    for boxes in detections:
        if not tracks[0]:
            centers = [(center(b, 1), center(b, 0)) for b in boxes]
            if centers[0] == centers[1]:
                raise ValueError('ambiguous initial identities')
            swap = centers[1] < centers[0]
        else:
            d = [[hypot(center(a[-1], 0) - center(b, 0), center(a[-1], 1) - center(b, 1))
                  for b in boxes] for a in tracks]
            direct, cross = d[0][0] + d[1][1], d[0][1] + d[1][0]
            margin = abs(direct - cross)
            if margin == 0 or margin < 10:
                raise ValueError('ambiguous assignment')
            swap = cross < direct
            if max(d[0][int(swap)], d[1][1-int(swap)]) > 550:
                raise ValueError('excessive displacement')
            margins.append(margin)
        swapped.append(swap)
        tracks[0].append(boxes[int(swap)])
        tracks[1].append(boxes[1-int(swap)])
    return dict(tracks=tracks, swapped=swapped, margins=margins)


def truth(key, t, identity):
    kind = key.removesuffix('_2')
    speed = {'still': 0, 'slow': 1, 'fast': 5, 'opposite': 5}[kind]
    offset = 100 if kind == 'opposite' and identity == 1 else 0
    x = 4 + abs((speed*t + offset + 37) % 200 - 100)
    y = 10 if identity == 0 else 67
    return [x-1, y-1, x+19, y+19]


def pixels(box):
    return [v*s/1000 for v, s in zip(box, (128, 96, 128, 96))]


def qualities(predictions, expected):
    distances = [hypot(*(center(p, a)-center(t, a) for a in (0, 1))) for p, t in zip(predictions, expected)]
    ious = [box_iou(p, t) for p, t in zip(predictions, expected)]
    return dict(mean_center_error_px=mean(distances), max_center_error_px=max(distances),
                mean_iou=mean(ious), min_iou=min(ious)) if distances else None


def score(file, key, digest):
    report = strict_json(file.read_text())
    if report['clip_sha256'] != digest or report['source_fps'] != 8 or report['total_frames'] != 256:
        raise ValueError('video provenance mismatch')
    records = report['records']
    if [r['frame'] for r in records] != INDICES or any(type(r['frame']) is not int for r in records):
        raise ValueError('incorrect sampled indices')
    counts = dict(first_answer_valid=0, retries=0, retry_valid=0, reflections=0, reflection_valid=0, missing=0)
    detections, single_quality = [], []
    for row in records:
        if row['seconds'] != row['frame']/8:
            raise ValueError('incorrect timestamp')
        first = maybe_boxes(row['first_answer'])
        retry = row['retry']
        if first is not None:
            counts['first_answer_valid'] += 1
            if retry is not None:
                raise ValueError('unnecessary retry')
            selected = first
        else:
            if not isinstance(retry, str):
                raise ValueError('missing retry response')
            counts['retries'] += 1
            selected = maybe_boxes(retry)
            counts['retry_valid'] += selected is not None
        reflected = row.get('mirrored')
        if reflected is not None:
            if selected is not None or not isinstance(reflected, str):
                raise ValueError('unexpected reflected request')
            counts['reflections'] += 1
            boxes = maybe_boxes(reflected)
            if boxes is not None:
                selected = [[1000 - x2, y1, 1000 - x1, y2] for x1, y1, x2, y2 in boxes]
                counts['reflection_valid'] += 1
        if selected != row['boxes']:
            raise ValueError('stored boxes differ from raw answer')
        detections.append(selected)
        if selected is None:
            counts['missing'] += 1
            continue
        predicted = list(map(pixels, selected))
        expected = [truth(key, row['frame'], i) for i in (0, 1)]
        costs = [sum(hypot(*(center(predicted[j], a)-center(expected[j ^ flip], a) for a in (0, 1))) for j in (0, 1)) for flip in (0, 1)]
        flip = int(costs[1] < costs[0])
        single_quality.append(dict(frame=row["frame"], truth_assignment_swapped=bool(flip),
                                   **qualities(predicted, [expected[j ^ flip] for j in (0, 1)])))
    output = dict(clip_sha256=digest, trace_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  counts=counts, detected_frames=len(single_quality), per_frame_quality=single_quality)
    rejected = 'incomplete pair detection' if counts['missing'] else None
    computed = None
    if rejected is None:
        try:
            computed = association(detections)
        except ValueError as error:
            rejected = str(error)
    if rejected:
        if report['result'] is not None or not report['reason']:
            raise ValueError('rejection inconsistent with stored result')
        return dict(output, status='rejected', reason=rejected, identities=None)
    result = report['result']
    if result is None or report['reason'] is not None or result['permutation_check'] is not True:
        raise ValueError('accepted association inconsistent')
    if result['tracks'] != computed['tracks'] or result['swapped'] != computed['swapped']:
        raise ValueError('identity association mismatch')
    if len(result['margins']) != len(computed['margins']) or any(abs(a-b)>1e-9 for a,b in zip(result['margins'], computed['margins'])):
        raise ValueError('association margins mismatch')
    shuffled = [pair[::-1] if i % 2 == 0 else pair for i, pair in enumerate(detections)]
    if association(shuffled)['tracks'] != computed['tracks']:
        raise ValueError('permutation instability')
    identities = []
    for identity, track in enumerate(computed['tracks']):
        predicted = list(map(pixels, track))
        expected = [truth(key, t, identity) for t in INDICES]
        # Compare the track assignment with a separate one-to-one assignment
        # against the two source positions. A reversed response alone is not an ID switch.
        labels = [identity ^ swap ^ row['truth_assignment_swapped']
                  for swap, row in zip(computed['swapped'], single_quality)]
        axes = {}
        for axis, name, scale in ((0,'horizontal',128), (1,'vertical',96)):
            observed = turns(INDICES, [center(b,axis) for b in track], 120)
            if observed != result['motion'][identity][name]:
                raise ValueError('motion inconsistent with raw boxes')
            expected_turns = turns(range(256), [1000*center(truth(key,t,identity),axis)/scale for t in range(256)], 120)
            axes[name] = match_events(observed, expected_turns)
        identities.append(dict(qualities(predicted, expected), id_switches=sum(a!=b for a,b in zip(labels,labels[1:])),
                               wrong_identity_frames=sum(j!=identity for j in labels), **axes))
    return dict(output, status='accepted', quality_evaluated=True, identities=identities, swapped=computed['swapped'], margins=computed['margins'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track_dir', type=Path)
    parser.add_argument('pair_report', type=Path)
    args = parser.parse_args()
    clips = strict_json(args.pair_report.read_text())['clips']
    results = {key: score(args.track_dir / (name+'.json'), key, clips[key]) for name,key in CLIPS.items()}
    print(json.dumps(dict(threshold=120, max_frame_error=MAX_GAP, sampled_indices=INDICES,
                          results=results), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
