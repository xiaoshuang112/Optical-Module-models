"""Build a grouped dataset of real detector crops and matching synthetic inputs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from optical_module_registration_baseline import (
    ANCHORS, associate_instances, decode_image, extract_anchors, read_annotation,
    template_data,
)

SIZE = (1024, 256)
SOURCE_IMAGE = '2026_11_17_0_4_50_658.jpg'
REGRESSIONS = {'2026_11_17_0_2_40_588.jpg', '2026_11_17_1_0_49_396.jpg'}


def warp(image, matrix, size=SIZE, mode=cv2.BORDER_CONSTANT):
    return cv2.warpAffine(image, matrix[:2], size, flags=cv2.INTER_LINEAR, borderMode=mode)


def transform(matrix, points):
    return np.asarray(points) @ matrix[:2, :2].T + matrix[:2, 2]


def normalization(bounds, margin=0.045):
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    scale = min(SIZE[0] / w, SIZE[1] / h) / (1 + 2 * margin)
    offset = np.array(SIZE) / 2 - scale * np.array([(x0+x1)/2, (y0+y1)/2])
    return np.array([[scale, 0, offset[0]], [0, scale, offset[1]], [0, 0, 1]])


def source_group(path):
    fields = path.stem.split('_')
    return int(fields[3]) * 6 + int(fields[4]) // 10


def split_name(group):
    if group in {0, 6, 12, 17, 23}:
        return 'test'
    if group % 5 == 3:
        return 'val'
    return 'train'


def bounds(shape):
    return np.r_[shape.points.min(0), shape.points.max(0)]


def iou(boxes, box):
    overlap = np.maximum(np.minimum(boxes[:, 2:], box[2:]) -
                         np.maximum(boxes[:, :2], box[:2]), 0).prod(1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1) + np.prod(box[2:] - box[:2])
    return overlap / np.maximum(area - overlap, 1)


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', default='0', help='Ultralytics device, e.g. 0 or cpu')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    (args.output / 'crops').mkdir(exist_ok=True)
    (args.output / 'mask').mkdir(exist_ok=True)
    template = args.inputs / 'template' / 'optical_module_template_v1.jpg'
    image, anchors, line = template_data(template, template.with_suffix('.json'))
    mat = normalization((0, 0, image.shape[1], image.shape[0]), margin=0.025)
    cv2.imwrite(str(args.output / 'template.png'), warp(image, mat))
    cv2.imwrite(str(args.output / 'template-mask.png'), warp(np.full(image.shape[:2], 255, np.uint8), mat))
    manifest = dict(template_transform=mat.tolist(), anchors=transform(mat, anchors).tolist(),
                    template_line=transform(mat, line).tolist(), records=[])
    sources = args.inputs / '2026-11-17'
    audit_file = args.inputs / '2026-11-17-registration-review' / 'registration_review.csv'
    with audit_file.open(encoding='utf-8-sig') as stream:
        audit = {(r['image'], int(r['gmk_shape'])): r for r in csv.DictReader(stream)}
    model = YOLO(args.weights)
    group_by_hash = {}
    audited_images = sorted({image_name for image_name, _ in audit})
    for number, image_name in enumerate(audited_images, 1):
        file = sources / image_name
        if file.name == SOURCE_IMAGE:
            continue
        group = source_group(file)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        previous_group = group_by_hash.setdefault(digest, group)
        if split_name(previous_group) != split_name(group):
            raise ValueError(f'Exact duplicate across splits: {file.name}')
        image = decode_image(file)
        annotation = read_annotation(file.with_suffix('.json'), image, file.name)
        prediction = model.predict(image, imgsz=1280, conf=0.25, device=args.device, verbose=False)[0]
        detections = prediction.boxes.xyxy.cpu().numpy()
        scores = prediction.boxes.conf.cpu().numpy()
        available = set(range(len(detections)))
        instances = sorted((x for x in associate_instances(annotation)[0] if len(x.boxes) == 1),
                           key=lambda x: bounds(x.boxes[0])[[1, 3]].mean())
        for rank, instance in enumerate(instances, 1):
            box = bounds(instance.boxes[0])
            key = (file.name, instance.boxes[0].index + 1)
            row = audit.get(key)
            if row is None:
                raise ValueError(f'Audit and source disagree for {key}')
            partial = row['reason'].startswith(('box touches', 'gmk box aspect'))
            overlap = iou(detections, box)
            match = max(available, key=lambda n: overlap[n], default=None)
            if match is not None and overlap[match] < 0.35:
                match = None
            if match is not None:
                available.remove(match)
            crop_box = detections[match] if match is not None else box
            # An excessively thin negative should stay in scale with the full module.
            normalized_box = crop_box.copy()
            normalized_box[3] = max(normalized_box[3], normalized_box[1] +
                                    (normalized_box[2]-normalized_box[0])/5.0)
            mat = normalization(normalized_box)
            name = f'{file.stem}-{rank}.jpg'
            cv2.imwrite(str(args.output / 'crops' / name), warp(image, mat))
            mask = np.full(image.shape[:2], 255, np.uint8)
            cv2.imwrite(str(args.output / 'mask' / (Path(name).stem+'.png')), warp(mask, mat))
            labels = {}
            for label, matches in instance.choices.items():
                if len(matches) == 1:
                    labels[label] = matches[0]
            true_anchors = extract_anchors(labels) if all(k in labels for k in ANCHORS) else None
            gt = labels.get('c_line')
            manifest['records'].append(dict(
                crop=name, image=file.name, index=instance.boxes[0].index + 1, rank=rank,
                box=box.tolist(), crop_box=crop_box.tolist(), split=split_name(group),
                group=group, partial=partial, matched=match is not None,
                detector_conf=float(scores[match]) if match is not None else None,
                detector_iou=float(overlap[match]) if match is not None else None,
                transform=mat.tolist(), original_status=row['status'], original_reason=row['reason'],
                anchors=true_anchors.tolist() if true_anchors is not None else None,
                gt=gt.points.tolist() if gt is not None and not gt.has_model_score else None,
                regression=file.name in REGRESSIONS,
            ))
        if number % 20 == 0:
            print(f'prepared {number} images, {len(manifest["records"])} ROIs', flush=True)
    output = args.output / 'manifest.json'
    output.with_suffix('.tmp').write_text(json.dumps(manifest, indent=2))
    output.with_suffix('.tmp').replace(output)
    print(Counter((r['split'], r['partial'], r['matched']) for r in manifest['records']))
    print('Manual anchors:', [(r['crop'], r['split']) for r in manifest['records'] if r['anchors']])
    print('Independent fourth-slot lines:', sum(r['gt'] is not None for r in manifest['records']))


if __name__ == '__main__':
    main()
