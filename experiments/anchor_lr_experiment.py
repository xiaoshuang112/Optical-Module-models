"""Compare three, L/R only, and five anchors on a single LabelMe template."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from anchor_lr_geometry import choose_anchors
from evaluate import choose, infer, stats, strong, tensor, write_rows
from grooves import groove_angle, rectify
from optical_module_registration_baseline import decode_image, fit_similarity, line_errors
from prepare import normalization, transform, warp
from train import Matcher, appearance, geometry, read_gray, visible


MODES = {'three': slice(0, 3), 'lr': slice(3, 5), 'five': slice(0, 5)}
OLD_LABELS = ('left_line', 'hole1', 'hole2')
NEW_LABELS = ('L_line', 'R_line')


@dataclass
class Template:
    image: np.ndarray
    mask: np.ndarray
    anchors: np.ndarray
    line: np.ndarray


def load_template(image_path, doc, data, manifest, anchor_labels=NEW_LABELS):
    image = decode_image(image_path)
    if doc['imagePath'] != image_path.name or (doc['imageHeight'], doc['imageWidth']) != image.shape[:2]:
        raise ValueError('Template annotation and image must agree')

    def only(label, shape_type):
        selected = [s for s in doc['shapes'] if s['label'] == label]
        if len(selected) != 1 or selected[0]['shape_type'] != shape_type:
            raise ValueError(f'Template requires one {shape_type} named {label}')
        points = np.asarray(selected[0]['points'], dtype=float)
        if (points.shape not in ((2, 2), (4, 2)) or not np.isfinite(points).all()
                or (shape_type == 'line' and len(points) != 2)):
            raise ValueError(f'Invalid points in {label}')
        return points

    matrix = normalization((0, 0, image.shape[1], image.shape[0]), margin=0.025)
    old = np.asarray([only(label, 'line' if label == 'left_line' else 'rectangle').mean(axis=0)
                      for label in OLD_LABELS])
    if len(set(OLD_LABELS + tuple(anchor_labels))) != 5:
        raise ValueError('L/R labels must be distinct from each other and the original anchors')
    new = np.asarray([only(label, 'line').mean(axis=0) for label in anchor_labels])
    annotated_line = transform(matrix, only('c_line', 'line'))
    cached_color = decode_image(data/'template.png')
    if (not np.array_equal(warp(image, matrix), cached_color)
            or not np.allclose(transform(matrix, old), manifest['anchors'], atol=1e-3)
            or not np.allclose(annotated_line, manifest['template_line'], atol=1e-3)):
        raise ValueError('Template appearance or existing reference geometry differs from the frozen template')
    anchors = np.vstack((np.asarray(manifest['anchors']), transform(matrix, new)))
    mask = read_gray(data/'template-mask.png')
    if not visible(mask, anchors).all() or anchors[-2, 0] >= anchors[-1, 0]:
        raise ValueError('Template anchors must be visible and L must be left of R')
    return Template(read_gray(data/'template.png'), mask, anchors, np.asarray(manifest['template_line']))


def fit_xfeat(match, template, anchors, mask, case):
    from xfeat_registration import fit_candidate

    first, second = match
    constrained = case in ('lr', 'five')
    area = (np.abs(first[:, None] - anchors[None, :]) <= [96, 48]).all(axis=-1)
    if constrained:
        nearby = area.any(axis=1)
        first, second, area = first[nearby], second[nearby], area[nearby]
    candidate = fit_candidate(first, second, template.anchors[:3], template.line, mask, template.mask)
    if candidate is None or not constrained:
        return candidate
    fit = fit_similarity(template.anchors[:3], candidate['points'])
    residual = np.linalg.norm(fit.transform(first) - second, axis=1)
    valid = (residual < 2.5) & visible(mask, second) & visible(template.mask, first)
    candidate['lr_inliers_min'] = int((area[:, -2:] & valid[:, None]).sum(axis=0).min())
    candidate['points'] = fit.transform(anchors)
    candidate['fitted_points'] = candidate['points']
    return candidate


def pose(candidate, anchor_points, line, case, source_angle, target_image, five_correction):
    if candidate is None:
        return None, 'no_hypothesis'
    fit = candidate
    refine_points = anchor_points
    if case == 'five':
        section = slice(0, 3) if five_correction == 'legacy' else slice(3, 5)
        fit = dict(candidate, points=candidate['fitted_points'][section])
        refine_points = anchor_points[section]
    correction = rectify(refine_points, line, fit, source_angle, target_image)
    high_confidence = strong(candidate) and candidate.get('lr_inliers_min', 4) >= 4
    status = 'strong_candidate' if high_confidence else 'weak_candidate'
    return correction[0] if correction is not None else candidate['line'], status


def encode(model, images, device):
    return model.encode(tensor(images, device))


def learned_candidate(anchors, line, features, mask):
    fitter = choose if len(anchors) == 3 else choose_anchors
    return fitter(anchors, line, *features, mask)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def real_crops(data, records, split='test'):
    for row in records:
        if row['split'] != split or row['partial'] or not row['matched']:
            continue
        crop = data / 'crops' / row['crop']
        yield (row['image'], row['index'], row['rank'], read_gray(crop),
               read_gray(data/'mask'/(crop.stem+'.png')), np.linalg.inv(row['transform']))


def cross_crops(inputs, detections):
    with detections.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    image_name = None
    for row in rows:
        if row['status'] == 'partial_review':
            continue
        if image_name != row['image']:
            image_name = row['image']
            image = cv2.cvtColor(decode_image(inputs/image_name), cv2.COLOR_BGR2GRAY)
            mask = np.full(image.shape, 255, np.uint8)
        matrix = normalization(json.loads(row['box']))
        rank = int(row['rank'])
        yield (image_name, rank, rank, warp(image, matrix), warp(mask, matrix), np.linalg.inv(matrix))


def score_real(model, template, encoded, angle, samples, references, device, xfeat, five_correction):
    rows = []
    for i, (image, index, rank, gray, mask, inverse) in enumerate(samples):
        start = time.perf_counter()
        target = encode(model, [gray], device)
        sync(device)
        encode_ms = 1000*(time.perf_counter()-start)
        match_ms = 0.0
        if xfeat:
            start = time.perf_counter()
            match = model.match(encoded[0], target[0])
            match_ms = 1000*(time.perf_counter()-start)
        for case, selection in MODES.items():
            start = time.perf_counter()
            anchors = template.anchors[selection]
            if xfeat:
                candidate = fit_xfeat(match, template, anchors, mask, case)
            else:
                matches = infer(model, encoded, target, anchors[None], device)
                candidate = learned_candidate(anchors, template.line, [a[0] for a in matches], mask)
            predicted, status = pose(candidate, anchors, template.line, case, angle, gray, five_correction)
            elapsed = encode_ms + match_ms + 1000*(time.perf_counter()-start)
            row = dict(case=case, image=image, index=index, rank=rank, status=status)
            if i > 0:
                row['roi_ms'] = elapsed
            if predicted is not None:
                row['pred_original'] = transform(inverse, predicted).tolist()
                key = (image, index)
                if key in references:
                    row.update(line_errors(np.asarray(row['pred_original']), references[key]))
            if candidate and 'lr_inliers_min' in candidate:
                row['lr_inliers_min'] = candidate['lr_inliers_min']
            rows.append(row)
    return rows


def synthetic(model, template, records, data, count, device, xfeat, five_correction):
    if not count:
        return []
    rng = np.random.default_rng(4137205)
    rows = []
    for start in range(0, count, 8):
        inputs = []
        for _ in range(min(8, count-start)):
            r = records[int(rng.integers(len(records)))]
            crop = data/'crops'/r['crop']
            image = read_gray(crop)
            mask = read_gray(data/'mask'/(crop.stem+'.png'))
            a, b = geometry(rng, 0.35), geometry(rng, 0.80)
            image_a, mask_a = appearance(warp(image, a, mode=cv2.BORDER_REFLECT_101), warp(mask, a), rng, False)
            image_b, mask_b = appearance(warp(image, b, mode=cv2.BORDER_REFLECT_101), warp(mask, b), rng, True)
            points_a, points_b = transform(a, template.anchors), transform(b, template.anchors)
            line_a, line_b = transform(a, template.line), transform(b, template.line)
            common = visible(mask_a, points_a).all() and visible(mask_b, points_b).all()
            inputs.append((image_a, image_b, mask_a, mask_b, points_a, line_a, line_b, common))
        features_a = encode(model, [x[0] for x in inputs], device)
        features_b = encode(model, [x[1] for x in inputs], device)
        query = np.asarray([item[4] for item in inputs])
        matches = None if xfeat else infer(model, features_a, features_b, query, device)
        for i, (image_a, image_b, mask_a, mask_b, points_a, line_a, line_b, common) in enumerate(inputs):
            if not common:
                continue
            match = model.match(features_a[i], features_b[i]) if xfeat else None
            angle = groove_angle(image_a, line_a)
            for case, selection in MODES.items():
                anchors = points_a[selection]
                if xfeat:
                    source = Template(image_a, mask_a, points_a, line_a)
                    candidate = fit_xfeat(match, source, anchors, mask_b, case)
                else:
                    candidate = learned_candidate(anchors, line_a, [m[i, selection] for m in matches], mask_b)
                predicted, status = pose(candidate, anchors, line_a, case, angle, image_b, five_correction)
                row = dict(case=case, pair=start+i, status=status)
                if predicted is not None:
                    row.update(line_errors(predicted, line_b))
                rows.append(row)
    return rows


def results_by_mode(rows):
    result = {}
    for case in MODES:
        subset = [r for r in rows if r['case'] == case]
        result[case] = dict(eligible=len(subset), counts=Counter(r['status'] for r in subset),
                            endpoint=stats([r['endpoint_max_error_px'] for r in subset if 'endpoint_max_error_px' in r]),
                            midpoint=stats([r['mid_error_px'] for r in subset if 'mid_error_px' in r]),
                            runtime_ms=stats([r['roi_ms'] for r in subset if 'roi_ms' in r]))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'template-image', 'annotation', 'reference', 'weights', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--cross-images', type=Path)
    parser.add_argument('--cross-boxes', type=Path)
    parser.add_argument('--backbone', default='resnet18')
    parser.add_argument('--xfeat', choices=('xfeat', 'xfeat-star'))
    parser.add_argument('--xfeat-repo', type=Path)
    parser.add_argument('--pairs', type=int, default=256)
    parser.add_argument('--five-correction', choices=('lr', 'legacy'), default='lr')
    parser.add_argument('--anchor-labels', nargs=2, metavar=('LEFT', 'RIGHT'), default=NEW_LABELS,
                        help='LabelMe line labels whose midpoints define the two added anchors')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device = torch.device('cpu' if args.cpu else 'cuda')
    if args.xfeat:
        from xfeat_registration import XFeatRegistration
        model = XFeatRegistration(args.xfeat_repo, args.weights, device, args.xfeat, 2048)
    else:
        model = (Matcher() if args.backbone == 'resnet18' else Matcher(backbone=args.backbone)).to(device).eval()
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    manifest = json.loads((args.data/'manifest.json').read_text())
    template = load_template(args.template_image, json.loads(args.annotation.read_text(encoding='utf-8-sig')),
                             args.data, manifest, args.anchor_labels)
    angle = groove_angle(template.image, template.line)
    if angle is None:
        raise ValueError('Missing fourth-slot direction on the template')
    encoded = encode(model, [template.image], device)
    refs = {(r['image'], r['index']): np.asarray(r['reviewed_original_px'])
            for r in json.loads(args.reference.read_text())['records']}
    records = manifest['records']
    real = score_real(model, template, encoded, angle, real_crops(args.data, records),
                      refs, device, args.xfeat, args.five_correction)
    held_out = [r for r in records if r['split'] == 'test' and not r['partial'] and r['matched']]
    synth = synthetic(model, template, held_out, args.data, args.pairs, device, args.xfeat, args.five_correction)
    cross = score_real(model, template, encoded, angle, cross_crops(args.cross_images, args.cross_boxes),
                       {}, device, args.xfeat, args.five_correction) if args.cross_images else []
    summary = dict(real=results_by_mode(real), synthetic=results_by_mode(synth),
                   cross_day=results_by_mode(cross), device=str(device),
                   parameters=dict(five_correction=args.five_correction,
                                   anchor_labels=list(args.anchor_labels),
                                   template_anchors_roi=template.anchors.tolist(),
                                   template_line_roi=template.line.tolist()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    for name, rows in [('real', real), ('synthetic', synth), ('cross-day', cross)]:
        if rows:
            write_rows(args.output/f'{name}.csv', rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
