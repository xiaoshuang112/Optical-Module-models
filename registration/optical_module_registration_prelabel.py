"""Create candidate registration labels in copies of checked LabelMe images."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from optical_module_registration_baseline import (
    ANCHORS, SAMPLE_ERRORS, Similarity, associate_instances, contains, decode_image,
    extract_anchors, fit_similarity, fit_two_point, read_annotation, touches_border,
)


PAD = 65
CSV_FIELDS = ('image', 'gmk_shape', 'group_id', 'status', 'method', 'reason', 'new_anchors',
              'left_match', 'hole1_match', 'hole2_match', 'anchor_rms_px', 'scale', 'rotation_deg')


def local_rectangle(points):
    low, high = points.min(axis=0), points.max(axis=0)
    return np.array([[low[0], low[1]], [high[0], low[1]], high, [low[0], high[1]]])


def image_features(gray):
    smooth = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    return (smooth, cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))


def seam_features(gray):
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    mean = cv2.blur(smooth, (31, 31))
    variance = cv2.blur(smooth**2, (31, 31)) - mean**2
    detail = np.clip((smooth-mean) / np.sqrt(np.maximum(variance, 0) + 36), -3, 3)
    return (detail, np.abs(cv2.Sobel(detail, cv2.CV_32F, 1, 0)),
            np.abs(cv2.Sobel(detail, cv2.CV_32F, 0, 1)))


def matrix(fit):
    return np.array([[fit.a, -fit.b, fit.tx], [fit.b, fit.a, fit.ty]])


def normalized_image(gray, fit, size):
    m = matrix(fit)
    m[:, 2] -= m[:, :2] @ [PAD, PAD]
    return cv2.warpAffine(gray, m, (size[0] + PAD*2, size[1] + PAD*2),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def template_patch(channels, low, high):
    x0, y0 = np.maximum(np.floor(low).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(high).astype(int), channels[0].shape[::-1])
    return (x0, y0, x1, y1), tuple(channel[y0:y1, x0:x1] for channel in channels)


def match_patch(target_channels, patch, radius, weight=(0.55, 0.225, 0.225)):
    (x0, y0, x1, y1), template_channels = patch
    dx, dy = radius
    response = None
    for factor, image, template in zip(weight, target_channels, template_channels):
        search = image[y0+PAD-dy:y1+PAD+dy, x0+PAD-dx:x1+PAD+dx]
        part = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        response = factor*part if response is None else response + factor*part
    _, score, _, (x, y) = cv2.minMaxLoc(response)
    if not np.isfinite(score):
        raise ValueError('Invalid patch correlation')
    return np.array([x-dx, y-dy], dtype=float), float(score)


class Template:
    def __init__(self, image_path, label_path):
        image = decode_image(image_path)
        annotation = read_annotation(label_path, image, image_path.name)
        if annotation.declared_size != annotation.image_size:
            raise ValueError('Template image dimensions differ from its annotation')
        labels = {s.label: s for s in annotation.shapes}
        if len(labels) != len(annotation.shapes) or set(labels) != {*ANCHORS, 'c_line', 'gmk'}:
            raise ValueError('Template requires one gmk box, one of each anchor, and one c_line')
        self.shapes = labels
        self.anchors = extract_anchors(labels)
        self.left_right = np.vstack((self.anchors[0], self.anchors[1:].mean(axis=0)))
        self.size = annotation.image_size
        self.low = labels['gmk'].points.min(axis=0)
        self.high = labels['gmk'].points.max(axis=0)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        channels = image_features(gray)
        left = labels['left_line'].points
        holes = np.vstack([labels[k].points for k in ANCHORS[1:]])
        self.left_patch = template_patch(channels, left.min(axis=0)-[62, 18], left.max(axis=0)+[62, 18])
        self.seam_patch = template_patch(seam_features(gray), left.min(axis=0)-[26, 12], left.max(axis=0)+[26, 12])
        self.right_patch = template_patch(channels, holes.min(axis=0)-[14, 24], holes.max(axis=0)+[13, 24])
        self.hole_patches = [template_patch(channels, labels[k].points.min(axis=0)-[12, 7],
                                            labels[k].points.max(axis=0)+[12, 7]) for k in ANCHORS[1:]]

    def propose(self, gray, box, manual, recover=False):
        if len(manual) == 3:
            target = extract_anchors(manual)
            fit = fit_similarity(self.anchors, target)
            return fit, dict(), 'three_manual_anchors'

        lo, hi = box.points.min(axis=0), box.points.max(axis=0)
        ratio = (hi-lo)/(self.high-self.low)
        if not 0.74 <= ratio[0]/ratio[1] <= 1.26:
            raise ValueError('gmk box aspect ratio suggests a partial module or a loose box')
        translation = (lo+hi)/2 - ratio[0]*(self.low+self.high)/2
        start = Similarity(float(ratio[0]), 0., *translation, 0., np.zeros(3))
        image = normalized_image(gray, start, self.size)
        channels = image_features(image)
        left_features = seam_features(image) if recover else channels
        left_patch = self.seam_patch if recover else self.left_patch
        left_weights = (0.10, 0.66, 0.24) if recover else (0.55, 0.225, 0.225)
        left, left_score = match_patch(left_features, left_patch, (55, 52), left_weights)
        right, right_score = match_patch(channels, self.right_patch, (55, 52))
        right_min = 0.55 if recover else 0.40
        if left_score < 0.40 or right_score < right_min or np.any(np.abs(np.vstack((left,right))) >= [54,51]):
            raise ValueError(f'Coarse texture match is weak or at search boundary ({left_score:.3f}, {right_score:.3f})')
        right_target = start.transform(self.left_right + np.vstack((left, right)))
        coarse = fit_similarity(self.left_right, right_target)
        if not 0.86 <= coarse.scale/start.scale <= 1.14 or abs(coarse.rotation_deg) > 10:
            raise ValueError('Coarse texture geometry disagrees with the reviewed box')

        image = normalized_image(gray, coarse, self.size)
        channels = image_features(image)
        left_features = seam_features(image) if recover else channels
        matches = [match_patch(left_features, left_patch, (16, 18), left_weights), *(
            match_patch(channels, kernel, (15, 15)) for kernel in self.hole_patches
        )]
        shapes, positions = {}, self.anchors.copy()
        scores = {}
        for i, (name, (offset, score)) in enumerate(zip(ANCHORS, matches)):
            if name in manual:
                shapes[name] = manual[name].points
                continue
            minimum = 0.43 if not recover or name == 'left_line' else 0.56
            if score < minimum:
                raise ValueError(f'{name} texture match is weak ({score:.3f})')
            if np.any(np.abs(offset) >= 15):
                raise ValueError(f'{name} texture peak touches the refinement search boundary')
            scores[name] = score
            positions[i] += offset
            points = coarse.transform(self.shapes[name].points + offset)
            shapes[name] = points if name == 'left_line' else local_rectangle(points)

        target = coarse.transform(positions)
        for i, name in enumerate(ANCHORS):
            if name in manual:
                points = manual[name].points
                target[i] = points.mean(axis=0) if name == 'left_line' else cv2.minAreaRect(points.astype(np.float32))[0]
        fit = fit_similarity(self.anchors, target)
        rms = float(np.sqrt(np.mean(fit.errors**2)))
        if rms / coarse.scale > (6 if recover else 10):
            raise ValueError(f'Anchor geometry does not agree ({rms:.1f} original pixels RMS)')
        proposals = {name: (shapes[name], scores[name]) for name in scores}
        if recover:
            lo, hi = box.points.min(axis=0), box.points.max(axis=0)
            if np.any(target <= lo) or np.any(target >= hi):
                raise ValueError('Recovered anchor centers fall outside the reviewed box')
            if abs(fit.rotation_deg) > 10 or not 0.86 <= fit.scale/start.scale <= 1.14:
                raise ValueError('Recovered geometry disagrees with the reviewed box')
            return fit, proposals, 'seam_texture_recovery'
        return fit, proposals, 'texture_plus_manual' if manual else 'texture'


def points_inside(points, size):
    return bool(np.all(points >= 0) and np.all(points < np.asarray(size)))


def proposed_shape(label, points, group, score, method):
    return dict(review_status='pending', label=label, score=round(score, 6),
                points=np.round(points, 4).tolist(), group_id=group, description='', difficult=False,
                shape_type='line' if label in ('left_line', 'c_line_pred') else 'rectangle', flags={},
                attributes={'registration_source': method, 'machine_proposal': True}, kie_linking=[])


def run(template, source, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    json_paths = sorted(source.glob('*.json'))
    counts = Counter()
    rows = []
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.registration-review-') as temp:
        stage = Path(temp)/'review'; stage.mkdir()
        for path in json_paths:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if data.get('checked') is not True:
                continue
            name = data['imagePath'].replace('\\', '/').rsplit('/', 1)[-1]
            image_path = source/name
            image = decode_image(image_path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            annotation = read_annotation(path, image, name)
            if annotation.scale_xy != (1., 1.):
                raise ValueError(f'Review copy requires original and LabelMe sizes to match: {name}')
            instances, _ = associate_instances(annotation)
            counts['reviewed_images'] += 1
            next_group = max([s.group for s in annotation.shapes if type(s.group) is int], default=0)+1
            additions = []
            for instance in instances:
                if not instance.boxes:
                    continue
                counts['gmk_boxes'] += len(instance.boxes)
                box = instance.boxes[0]
                row = dict(image=name, gmk_shape=box.index+1, group_id=box.group, status='skipped')
                rows.append(row)
                if len(instance.boxes) != 1:
                    row['reason'] = 'ambiguous group_id'
                    continue
                if box.incomplete or touches_border(box, annotation.image_size):
                    row['reason'] = 'box touches frame border or is marked incomplete'
                    continue
                if any(len(instance.choices[key])>1 or key in instance.ambiguous for key in ANCHORS):
                    row['reason'] = 'ambiguous existing anchor labels'
                    continue
                manual = {key: instance.choices[key][0] for key in ANCHORS if instance.choices[key]}
                if any(s.incomplete or touches_border(s, annotation.image_size) or not contains(box, s)
                       for s in manual.values()):
                    row['reason'] = 'existing anchors are incomplete or outside their box'
                    continue
                try:
                    fit, new_shapes, method = template.propose(gray, box, manual)
                    line = fit.transform(template.shapes['c_line'].points)
                    if not all(points_inside(points, annotation.image_size)
                               for points in [line, *(value[0] for value in new_shapes.values())]):
                        raise ValueError('Candidate registration points extend outside the image')
                except SAMPLE_ERRORS as exc:
                    row['reason'] = str(exc)
                    continue
                group = box.group if box.group is not None else next_group
                next_group += box.group is None
                for original in (box, *manual.values(), *instance.choices['c_line']):
                    if original.group is None:
                        data['shapes'][original.index]['group_id'] = group
                additions.extend(proposed_shape(key, points, group, score, method)
                                 for key, (points, score) in new_shapes.items())
                proposal_score = min((score for _, score in new_shapes.values()), default=1.)
                additions.append(proposed_shape('c_line_pred', line, group, proposal_score, method))
                row.update(status='candidate', group_id=group, method=method, new_anchors=len(new_shapes),
                           anchor_rms_px=round(float(np.sqrt(np.mean(fit.errors**2))), 4),
                           scale=round(fit.scale, 6), rotation_deg=round(fit.rotation_deg, 4))
                for key, field in zip(ANCHORS, ('left_match', 'hole1_match', 'hole2_match')):
                    if key in new_shapes:
                        row[field] = round(new_shapes[key][1], 4)
            data['checked'] = False
            data['imagePath'] = name
            data['imageData'] = None
            data['shapes'].extend(additions)
            counts['images_with_candidates'] += bool(additions)
            counts['generated_shapes'] += len(additions)
            shutil.copy2(image_path, stage/name)
            (stage/path.name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                                        encoding='utf-8')
            if counts['reviewed_images'] % 20 == 0:
                print(f'Processed {counts["reviewed_images"]} reviewed images', flush=True)
        counts['candidate_instances'] = sum(row['status']=='candidate' for row in rows)
        counts['skipped_instances'] = sum(row['status']!='candidate' for row in rows)
        if not counts['reviewed_images']:
            raise ValueError('No images marked checked in the selected source directory')
        with (stage/'registration_review.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps(dict(counts), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template-image', type=Path, required=True)
    parser.add_argument('--template-json', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(Template(args.template_image, args.template_json), args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
