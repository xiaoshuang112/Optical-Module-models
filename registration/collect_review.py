"""Freeze reviewed model-assisted lines and compare them with the original export."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from optical_module_registration_baseline import (
    associate_instances, contains, decode_image, line_errors, parse_annotation, stats,
)
from prepare import transform


def box_bounds(shape):
    return np.r_[shape.points.min(0), shape.points.max(0)]


def box_iou(first, second):
    overlap = np.maximum(0, np.minimum(first[2:], second[2:]) -
                         np.maximum(first[:2], second[:2])).prod()
    union = (first[2:]-first[:2]).prod() + (second[2:]-second[:2]).prod() - overlap
    return overlap / union


def checked_annotation(document, size):
    shapes = []
    for s in document['shapes']:
        if s['label'] not in ('c_line', 'c_line_pred', 'c_line_reviewed'):
            shapes.append(s)
        elif (s['label'] in ('c_line', 'c_line_reviewed') or
              document.get('checked') is True):
            shapes.append(dict(s, label='c_line'))
    return parse_annotation(dict(document, shapes=shapes), size)


def predictions(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return {(r['image'], int(r['index'])): r for r in csv.DictReader(source)}


def comparison(original, reviewed):
    order = min((reviewed, reviewed[::-1]), key=lambda p: np.linalg.norm(p-original, axis=1).sum())
    before = original[1]-original[0]
    normal = np.array([-before[1], before[0]])/np.linalg.norm(before)
    corrections = (order-original) @ normal
    return dict(line_errors(original, reviewed), signed_shift_a_px=float(corrections[0]),
                signed_shift_b_px=float(corrections[1]))


def collect(review, original_csv, crop_manifest):
    source = json.loads(crop_manifest.read_text())['records']
    jobs = {}
    for row in source:
        jobs.setdefault(row['image'], []).append(row)
    before = predictions(original_csv)
    accepted, skipped, reviewed_images, source_shapes = [], [], [], Counter()
    for name, records in sorted(jobs.items()):
        image_path = review/name
        label_path = image_path.with_suffix('.json')
        image = decode_image(image_path)
        raw = label_path.read_bytes()
        document = json.loads(raw.decode('utf-8-sig'))
        h, w = image.shape[:2]
        annotation = checked_annotation(document, (w, h))
        if name != annotation.filename:
            raise ValueError(f'Image and label names disagree: {name}')
        instances, unassigned = associate_instances(annotation)
        used = set()
        by_source = []
        for rec in records:
            row = {k: rec[k] for k in ('image', 'index', 'rank', 'split', 'group', 'crop', 'transform')}
            previous_box = np.asarray(rec['box'])
            fitting = [i for i in instances if len(i.boxes) == 1
                       and box_iou(box_bounds(i.boxes[0]), previous_box) >= 0.90]
            if len(fitting)!=1 or fitting[0].boxes[0].index in used:
                skipped.append(dict(row, reason='box_cannot_be_matched'))
                continue
            instance = fitting[0]
            used.add(instance.boxes[0].index)
            options = instance.choices['c_line']
            if len(options)!=1:
                skipped.append(dict(row, reason=('multiple_reviewed_lines' if len(options)>1 else
                                                 'no_line_on_partial' if rec['partial'] else
                                                 'no_reviewed_line')))
                continue
            line = options[0]
            if (line.incomplete or not contains(instance.boxes[0], line)
                    or np.any(line.points < 0) or np.any(line.points >= [w, h])):
                skipped.append(dict(row, reason='line_incomplete_or_outside_module'))
                continue
            if rec['partial']:
                skipped.append(dict(row, reason='line_on_previously_partial_requires_review'))
                continue
            old = before[name, rec['index']]
            orig_line = np.asarray(json.loads(old['pred_original'])) if old.get('pred_original') else None
            manual = line.points
            status = 'reviewed_added'
            if orig_line is not None:
                delta = comparison(orig_line, manual)
                status = ('reviewed_adjusted' if delta['endpoint_max_error_px']>0.001
                          else 'reviewed_unchanged')
                row.update(delta)
                row['before_original_px'] = orig_line.tolist()
            reviewed_box = box_bounds(instance.boxes[0])
            row.update(status=status, group_id=instance.boxes[0].group,
                       gmk_box_edited=bool(np.max(np.abs(reviewed_box-previous_box)) > 0.25),
                       reviewed_box_original_px=reviewed_box.tolist(),
                       label='c_line_reviewed', annotation_source='reviewed_model_assisted',
                       reviewed_original_px=manual.tolist(),
                       reviewed_roi_px=transform(np.asarray(rec['transform']), manual).tolist(),
                       old_status=rec['original_status'], model_status=old['status'])
            accepted.append(row)
            by_source.append(row)
        source_shapes.update(s['label'] for s in document['shapes'])
        if by_source:
            reviewed_images.append(dict(image=name, size=[w, h], checked=document.get('checked'),
                                        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                                        annotation_sha256=hashlib.sha256(raw).hexdigest()))
        skipped.extend(dict(image=name, source_index=s.index, reason='line_without_unique_box')
                       for s in unassigned if s.label=='c_line')
    return accepted, skipped, reviewed_images, source_shapes


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    fields = ('mid_error_px', 'endpoint_mean_error_px', 'endpoint_max_error_px', 'angle_error_deg',
              'mid_perpendicular_error_px', 'length_error_percent')
    return dict(status=Counter(r['status'] for r in rows),
                metrics={m: stats([r[m] for r in rows if m in r]) for m in fields},
                mid_delta_gt_5=sum(r.get('mid_error_px',0)>5 for r in rows),
                max_endpoint_delta_gt_10=sum(r.get('endpoint_max_error_px',0)>10 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('review', 'original-csv', 'crop-manifest', 'output'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    samples, skipped, images, shapes = collect(args.review, args.original_csv, args.crop_manifest)
    if not samples:
        raise ValueError('No reviewed centers were associated with modules')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(image_root=str(args.review.resolve()), images=images, records=samples,
                    source_labels=shapes, split_strategy='original_capture_groups')
    (args.output/'line_dataset.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    write_csv(args.output/'per_module.csv', samples)
    write_csv(args.output/'skipped.csv', skipped)
    summary = dict(
        images=len(images), skips=Counter(r['reason'] for r in skipped),
        all=summarize(samples),
        adjusted=summarize([r for r in samples if r['status']=='reviewed_adjusted']),
        splits={split:summarize([r for r in samples if r['split']==split])
                for split in ('train', 'val', 'test')},
        third_row=summarize([r for r in samples if r['rank']==3]),
        old_texture_misses=summarize([r for r in samples if r['old_status']=='skipped']),
    )
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
