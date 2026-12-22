#!/usr/bin/env python3
"""Audit raw detections, independently associate identities, and score occlusion."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from statistics import mean
from score_qwen3_vl_pairs import strict_json, box_iou, center

NAMES = ('single_gap', 'both_gap', 'cross', 'too_long')


def parse(raw):
    if not isinstance(raw, str) or len(raw.encode()) > 32768:
        raise ValueError('invalid raw response')
    text = raw.strip()
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', text, re.I | re.S)
    value = strict_json(fence.group(1) if fence else text)
    entries = value if isinstance(value, list) else [value]
    if len(entries) > 2:
        raise ValueError('too many detections')
    boxes = []
    for entry in entries:
        if not isinstance(entry,dict) or set(entry)-{'bbox_2d','label'}:
            raise ValueError('unexpected fields')
        if 'label' in entry and (not isinstance(entry['label'],str) or not entry['label'].strip()):
            raise ValueError('invalid label')
        box = entry.get('bbox_2d')
        if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError('invalid coordinates')
        if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
            raise ValueError('invalid bounds')
        if box in boxes:
            raise ValueError('duplicate boxes')
        boxes.append(box)
    return boxes


def maybe(raw):
    try:
        return parse(raw)
    except (ValueError, TypeError):
        return None


def distance(a, b):
    return math.hypot(center(a, 0)-center(b, 0), center(a, 1)-center(b, 1))


def associate(detections):
    tracks, history = [[], []], [[], []]
    assignments, reacquired = [], [[], []]
    gaps = [0, 0]
    for t, boxes in enumerate(detections):
        if boxes is None:
            raise ValueError('invalid detection')
        if t == 0:
            if len(boxes) != 2:
                raise ValueError('initial pair missing')
            keys = [(center(b,1), center(b,0)) for b in boxes]
            if keys[0] == keys[1]:
                raise ValueError('ambiguous initial identities')
            chosen = (2,1) if keys[1] < keys[0] else (1,2)
        else:
            predicted = []
            for h in history:
                last_t, last = h[-1]
                if len(h) == 1:
                    predicted.append(last)
                else:
                    prev_t, prev = h[-2]
                    predicted.append([v+(v-u)*(t-last_t)/(last_t-prev_t) for u,v in zip(prev,last)])
            candidates = [(0,0)] if not boxes else ([(1,0),(0,1)] if len(boxes)==1 else [(1,2),(2,1)])
            feasible = []
            for choice in candidates:
                costs = [distance(predicted[i],boxes[j-1]) for i,j in enumerate(choice) if j]
                if all(c<=250 for c in costs):
                    feasible.append((sum(costs),choice))
            feasible.sort()
            if not feasible:
                raise ValueError('distance exceeded')
            if len(feasible)>1 and feasible[1][0]-feasible[0][0]<20:
                raise ValueError('ambiguous assignment')
            chosen = feasible[0][1]
        assignments.append(list(chosen))
        for i,j in enumerate(chosen):
            box = boxes[j-1] if j else None
            tracks[i].append(box)
            if box is None:
                gaps[i]+=1
                if gaps[i]>4:
                    raise ValueError('gap exceeded')
            else:
                if gaps[i]:
                    reacquired[i].append(t)
                gaps[i]=0
                history[i].append((t,box))
                history[i]=history[i][-2:]
    return dict(tracks=tracks, assignments=assignments, reacquired=reacquired)


def truth(name,t,i):
    x = 10+4*t if i==0 else 134-4*t
    y = 54 if name=='cross' else (22 if i==0 else 90)
    return [x,y,x+16,y+16]


def visible(name,t,i):
    return not ((name=='single_gap' and ((i==0 and 14<=t<=16) or (i==1 and 22<=t<=23))) or
                (name=='both_gap' and 13<=t<=15) or (name=='cross' and 14<=t<=17) or
                (name=='too_long' and 12<=t<=17))


def pixels(box):
    return [v*s/1000 for v,s in zip(box,(160,128,160,128))]


def verify_video(path):
    payload = subprocess.run([os.getenv('LIFEAI_FFPROBE', 'ffprobe'), '-v', 'error', '-select_streams', 'v:0',
        '-count_frames', '-show_entries', 'stream=width,height,nb_read_frames',
        '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    streams = strict_json(payload.stdout)['streams']
    if len(streams) != 1 or (streams[0]['width'], streams[0]['height'],
            int(streams[0]['nb_read_frames'])) != (160, 128, 32):
        raise ValueError('unexpected video geometry or frame count')


def filtered_association(detections, ratio):
    """Apply the same geometric feasibility rule independently of the detector."""
    if not detections or not detections[0] or len(detections[0]) != 2:
        raise ValueError("initial pair missing")
    if not math.isfinite(ratio) or ratio < 1:
        raise ValueError("invalid scale ratio")
    def area(b):
        return (b[2]-b[0]) * (b[3]-b[1])
    low = min(map(area, detections[0]))/ratio
    high = max(map(area, detections[0]))*ratio
    retained, discarded, filtered = [], [], []
    for boxes in detections:
        if boxes is None:
            raise ValueError("invalid detection")
        keep = [i for i,b in enumerate(boxes) if low <= area(b) <= high]
        retained.append(keep)
        discarded.append([i+1 for i in range(len(boxes)) if i not in keep])
        filtered.append([boxes[i] for i in keep])
    return filtered, retained, discarded


def score(directory,name,replay=None):
    file=directory/(name+'.json')
    report=strict_json(file.read_text())
    verify_video(directory/(name+'.mp4'))
    digest=hashlib.sha256((directory/(name+'.mp4')).read_bytes()).hexdigest()
    if (report.get('max_gap',4),report.get('max_distance',250),report.get('min_margin',20)) != (4,250,20):
        raise ValueError('association parameters changed')
    if report['name']!=name or report['clip_sha256']!=digest:
        raise ValueError('clip provenance mismatch')
    rows=report['records']
    if len(rows)!=32 or any(type(r['frame']) is not int for r in rows) or [r['frame'] for r in rows]!=list(range(32)):
        raise ValueError('invalid source frames')
    detections=[]
    stats=dict(first_valid=0,retries=0,retry_valid=0,invalid=0,empty=0)
    for row in rows:
        selected=maybe(row['raw'])
        retry=row['retry']
        if selected is None:
            if not isinstance(retry,str):
                raise ValueError('missing retry')
            stats['retries']+=1
            selected=maybe(retry)
            if selected is not None:
                stats['retry_valid']+=1
                selected=[[1000-b[2],b[1],1000-b[0],b[3]] for b in selected]
        else:
            stats['first_valid']+=1
            if retry is not None:
                raise ValueError('retry after valid response')
        if row['boxes']!=selected:
            raise ValueError('raw/stored boxes mismatch')
        stats['invalid']+=selected is None
        stats['empty']+=selected==[]
        detections.append(selected)
    raw_count = sum(len(v or []) for v in detections)
    discarded = [[] for _ in detections]
    if replay is not None:
        if replay['max_area_ratio'] != 4.0:
            raise ValueError('unexpected replay threshold')
        report = replay['results'][name]
        if report['trace_sha256'] != hashlib.sha256(file.read_bytes()).hexdigest():
            raise ValueError("replay trace mismatch")
        detections, retained, discarded = filtered_association(detections, replay['max_area_ratio'])
    stats.update(raw_detections=raw_count, discarded=sum(map(len,discarded)))
    # Framewise localization remains available even if association is rejected.
    quality=[]
    for t,boxes in enumerate(detections):
        expected=[truth(name,t,i) for i in (0,1) if visible(name,t,i)]
        predicted=list(map(pixels,boxes or []))
        candidates=sorted((distance(p,g),pi,gi) for pi,p in enumerate(predicted) for gi,g in enumerate(expected))
        used_p,used_g=set(),set()
        errors,ious=[],[]
        for error,pi,gi in candidates:
            if pi in used_p or gi in used_g or box_iou(predicted[pi],expected[gi])<0.1:
                continue
            used_p.add(pi); used_g.add(gi)
            errors.append(error); ious.append(box_iou(predicted[pi],expected[gi]))
        quality.append(dict(frame=t,visible=len(expected),hidden=2-len(expected),detections=len(predicted),
                            discarded=discarded[t],
                            missed=len(expected)-len(used_g),false_detections=len(predicted)-len(used_p),
                            center_errors_px=errors,ious=ious))
    output=dict(clip_sha256=digest,trace_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                detection=stats,frames=quality,localization_match_min_iou=0.1,
                expected_overlong_rejection=name=='too_long')
    try:
        computed=associate(detections)
    except ValueError as error:
        if report['result'] is not None or not report['reason']:
            raise ValueError('inconsistent rejection')
        return dict(output,status='rejected',reason=str(error),identities=None,
                    overlong_rejection_confirmed=name=='too_long' and str(error)=='gap exceeded')
    if replay is not None:
        computed['assignments'] = [[keep[j-1]+1 if j else 0 for j in row]
            for keep,row in zip(retained,computed['assignments'])]
        computed['discarded'] = discarded
    if report['reason'] is not None or report['result'] is None:
        raise ValueError('unexpected stored rejection')
    if any(report['result'][k]!=v for k,v in computed.items()):
        raise ValueError('association result mismatch')
    first=list(map(pixels,[computed['tracks'][i][0] for i in (0,1)]))
    direct=sum(distance(first[i],truth(name,0,i)) for i in (0,1))
    reverse=sum(distance(first[i],truth(name,0,1-i)) for i in (0,1))
    if direct==reverse:
        raise ValueError('ambiguous ground truth initial mapping')
    mapping=[1,0] if reverse<direct else [0,1]
    identities=[]
    for track_id,truth_id in enumerate(mapping):
        errors,ious,labels=[],[],[]
        missing_visible=hallucinated=0
        recovery=[]
        for t,box in enumerate(computed['tracks'][track_id]):
            present=visible(name,t,truth_id)
            missing_visible+=present and box is None
            hallucinated+=not present and box is not None
            if box is None:
                continue
            p=pixels(box)
            if present:
                errors.append(distance(p,truth(name,t,truth_id)))
                ious.append(box_iou(p,truth(name,t,truth_id)))
            labels.append(min((0,1),key=lambda i:distance(p,truth(name,t,i))))
            if t in computed['reacquired'][track_id]:
                recovery.append(dict(frame=t,center_error_px=distance(p,truth(name,t,truth_id)),visible=present))
        expected_recovery=[t for t in range(1,32) if visible(name,t,truth_id) and not visible(name,t-1,truth_id)]
        identities.append(dict(track_id=track_id+1,truth_id=truth_id+1,
            mean_center_error_px=mean(errors) if errors else None,max_center_error_px=max(errors) if errors else None,
            mean_iou=mean(ious) if ious else None,missing_visible=missing_visible,hallucinated_hidden=hallucinated,
            id_switches=sum(a!=b for a,b in zip(labels,labels[1:])),wrong_identity_observations=sum(i!=truth_id for i in labels),
            reacquired=computed['reacquired'][track_id],expected_reacquired=expected_recovery,recovery=recovery))
    return dict(output,status='accepted',identities=identities,overlong_rejection_confirmed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir',type=Path)
    parser.add_argument('--replay', type=Path)
    args=parser.parse_args()
    replay=strict_json(args.replay.read_text()) if args.replay else None
    print(json.dumps(dict(max_gap=4,max_distance=250,min_margin=20,
        max_area_ratio=4 if replay is not None else None,
        results={name:score(args.trace_dir,name,replay) for name in NAMES}),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
