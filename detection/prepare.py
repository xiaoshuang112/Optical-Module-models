"""Audit the 2026-11-17 LabelMe batch and build a versioned YOLO detection dataset."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
import yaml


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
AUXILIARY = {'hole1', 'hole2', 'left_line', 'c_line', 'c_line_pred', 'c_line_reviewed'}
SPLITS = {4: 'val', 7: 'test'}


def image_paths(source):
    images = {}
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in images:
                raise ValueError(f'Multiple images for stem {path.stem}')
            images[path.stem] = path
    return images


def read_pair(label, image):
    doc = json.loads(label.read_text(encoding='utf-8-sig'))
    if str(doc.get('imagePath', '')).replace('\\', '/').split('/')[-1] != image.name:
        raise ValueError(f'Wrong imagePath in {label.name}')
    with Image.open(image) as frame:
        frame.load()
        w, h = frame.size
        pixel_hash = hashlib.sha256(frame.tobytes()).hexdigest()
        thumb = np.asarray(frame.convert('L').resize((64, 48)), dtype=np.float32)
    if (doc.get('imageWidth'), doc.get('imageHeight')) != (w, h):
        raise ValueError(f'Image dimensions differ in {label.name}')
    boxes, clipped, ignored = [], [], Counter()
    if not isinstance(doc.get('shapes'), list):
        raise ValueError(f'Missing LabelMe shapes in {label.name}')
    for index, shape in enumerate(doc['shapes']):
        name = shape['label']
        if name in AUXILIARY:
            ignored[name] += 1
            continue
        if name != 'gmk' or shape.get('shape_type') != 'rectangle':
            raise ValueError(f'Unexpected target in {label.name} shape {index}: {name}')
        points = shape['points']
        if len(points) not in (2, 4) or any(len(point) != 2 for point in points):
            raise ValueError(f'Invalid rectangle in {label.name} shape {index}')
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for p in points for v in p):
            raise ValueError(f'Invalid coordinates in {label.name} shape {index}')
        x, y = zip(*points)
        x1, y1, x2, y2 = min(x), min(y), max(x), max(y)
        if len(points) == 4 and set(map(tuple, points)) != {(x1, y1), (x2, y1), (x1, y2), (x2, y2)}:
            raise ValueError(f'Four points do not make a horizontal box in {label.name} shape {index}')
        if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
            raise ValueError(f'Box exceeds frame by more than 1 px in {label.name} shape {index}')
        box = [max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2)]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f'Empty box in {label.name} shape {index}')
        if box != [x1, y1, x2, y2]:
            clipped.append({'shape': index, 'before': [x1, y1, x2, y2], 'after': box})
        if any(iou(box, other) > 0.5 for other in boxes):
            raise ValueError(f'Possible duplicate target in {label.name} shape {index}')
        boxes.append(box)
    if not boxes:
        raise ValueError(f'No gmk targets in {label.name}')
    return dict(image=image.name, label=label.name, boxes=boxes, size=[w, h],
                clipped=clipped, auxiliary=dict(ignored), pixel_sha256=pixel_hash,
                image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                label_sha256=hashlib.sha256(label.read_bytes()).hexdigest()), thumb


def iou(a, b):
    overlap = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap)


def audit(source):
    images = image_paths(source)
    labels = sorted(source.glob('*.json'), key=lambda p: tuple(map(int, p.stem.split('_'))))
    missing = [p.name for p in labels if p.stem not in images]
    if missing:
        raise ValueError(f'Orphan labels: {missing}')
    records, thumbnails, seen = [], [], {}
    round_id = 1
    for label in labels:
        row, thumb = read_pair(label, images[label.stem])
        key = row['pixel_sha256']
        if key in seen:
            raise ValueError(f'Duplicate decoded images: {row["image"]}, {seen[key]}')
        seen[key] = row['image']
        row.update(round=round_id, split=SPLITS.get(round_id, 'train'))
        records.append(row)
        thumbnails.append(thumb)
        # The capture sequence removes objects one at a time, ending each full round at one.
        if len(row['boxes']) == 1:
            round_id += 1
    counts = Counter(row['round'] for row in records)
    if list(counts.values()) != [8, 12, 12, 12, 12, 12, 12, 1]:
        raise ValueError(f'Unexpected capture round counts: {counts}. Review split before training.')
    nearest = []
    for i, row in enumerate(records):
        peers = [j for j, peer in enumerate(records) if peer['split'] != row['split']]
        distance, j = min((float(np.abs(thumbnails[i] - thumbnails[j]).mean()), j) for j in peers)
        nearest.append({'image': row['image'], 'nearest_other_split': records[j]['image'],
                        'thumbnail_mae_0_to_255': round(distance, 3)})
    return dict(source=str(source), records=records, counts=dict(Counter(r['split'] for r in records)),
                box_counts={s: sum(len(r['boxes']) for r in records if r['split'] == s)
                            for s in ('train', 'val', 'test')},
                unlabeled_images=sorted(images[k].name for k in images.keys() - {p.stem for p in labels}),
                nearest_across_splits=nearest)


def audit_reviewed(source, prior_audit):
    """Add checked images to training while retaining the previous evaluation split."""
    prior_rows = {row['image']: row for row in prior_audit['records']}
    images = image_paths(source)
    labels = sorted(source.glob('*.json'))
    if {label.stem for label in labels} != set(images):
        raise ValueError('The snapshot must contain one LabelMe file per image')
    records, seen = [], {}
    for label in labels:
        doc = json.loads(label.read_text(encoding='utf-8-sig'))
        if doc.get('checked') is not True:
            raise ValueError(f'Label is not marked as reviewed: {label.name}')
        row, _ = read_pair(label, images[label.stem])
        key = row['pixel_sha256']
        if key in seen:
            raise ValueError(f'Duplicate decoded images: {row["image"]}, {seen[key]}')
        seen[key] = row['image']
        prior = prior_rows.get(row['image'])
        if prior:
            if row['image_sha256'] != prior['image_sha256']:
                raise ValueError(f'Previously used image changed: {row["image"]}')
            if prior['split'] in ('val', 'test') and row['label_sha256'] != prior['label_sha256']:
                raise ValueError(f'Frozen evaluation label changed: {row["label"]}')
            row.update(round=prior['round'], split=prior['split'])
        else:
            row['split'] = 'train'
        records.append(row)
    if not prior_rows.keys() <= {row['image'] for row in records}:
        raise ValueError('Previously used images are missing from the reviewed snapshot')
    return dict(source=str(source), records=records, counts=dict(Counter(row['split'] for row in records)),
                box_counts={s: sum(len(r['boxes']) for r in records if r['split'] == s)
                            for s in ('train', 'val', 'test')},
                unlabeled_images=[], added_train_images=len(records) - len(prior_rows))


def write_dataset(source, output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}-') as tmp:
        stage = Path(tmp) / 'dataset'
        for split in ('train', 'val', 'test'):
            for kind in ('images', 'labels'):
                (stage / kind / split).mkdir(parents=True)
        for row in result['records']:
            filename, split = row['image'], row['split']
            shutil.copy2(source / filename, stage / 'images' / split / filename)
            w, h = row['size']
            lines = []
            for x1, y1, x2, y2 in row['boxes']:
                box = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
                lines.append('0 ' + ' '.join(f'{value:.9f}' for value in box))
            (stage / 'labels' / split / (Path(filename).stem + '.txt')).write_text('\n'.join(lines) + '\n')
        (stage / 'data.yaml').write_text(yaml.safe_dump(dict(path=str(output), train='images/train',
                                                            val='images/val', test='images/test', names={0: 'gmk'})))
        (stage / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        stage.rename(output)
    summary = {k: result[k] for k in ('counts', 'box_counts')}
    summary['unlabeled'] = len(result['unlabeled_images'])
    summary['clipped'] = sum(len(row['clipped']) for row in result['records'])
    summary['ignored_auxiliary'] = sum(sum(row['auxiliary'].values()) for row in result['records'])
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reviewed-from', type=Path, help='Previous audit.json with frozen evaluation splits')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    if args.reviewed_from:
        result = audit_reviewed(source, json.loads(args.reviewed_from.read_text()))
    else:
        result = audit(source)
    write_dataset(source, args.output.resolve(), result)
