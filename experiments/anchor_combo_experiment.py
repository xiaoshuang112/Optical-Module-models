"""Compare anchor subsets using shared candidate matches and fixed data splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from anchor_lr_experiment import Template, cross_crops, encode, load_template, real_crops
from anchor_lr_geometry import choose_anchors
from evaluate import choose, infer, strong, write_rows
from grooves import groove_angle, rectify
from optical_module_registration_baseline import fit_similarity, line_errors
from prepare import transform, warp
from train import Matcher, appearance, geometry, read_gray, visible


@dataclass(frozen=True)
class Combination:
    roles: tuple
    refine: tuple
    support: tuple = ()


THREE = (0, 1, 2)
SHORT = (3, 4)
LONG = (5, 6)
COMBINATIONS = {
    'three': Combination(THREE, THREE),
    'short': Combination(SHORT, SHORT, SHORT),
    'long': Combination(LONG, LONG, LONG),
    'three-short': Combination(THREE + SHORT, SHORT, SHORT),
    'three-long': Combination(THREE + LONG, LONG, LONG),
    'three-L1': Combination(THREE + (5,), THREE, (5,)),
    'three-R1': Combination(THREE + (6,), THREE, (6,)),
    'three-L1-R': Combination(THREE + (5, 4), (5, 4), (5, 4)),
    'three-L-R1': Combination(THREE + (3, 6), (3, 6), (3, 6)),
    'left-hole1-long': Combination((0, 1) + LONG, LONG, LONG),
    'left-hole2-long': Combination((0, 2) + LONG, LONG, LONG),
    'holes-long': Combination((1, 2) + LONG, LONG, LONG),
    'left-long': Combination((0,) + LONG, LONG, LONG),
    'hole1-long': Combination((1,) + LONG, LONG, LONG),
    'hole2-long': Combination((2,) + LONG, LONG, LONG),
    'all-seven': Combination(THREE + SHORT + LONG, LONG, LONG),
}


def xfeat_candidate(match, source, mask, combination):
    from xfeat_registration import fit_candidate

    first, second = match
    legacy = source.anchors[list(THREE)]
    if not combination.support:
        return fit_candidate(first, second, legacy, source.line, mask, source.mask)

    roles = list(combination.roles)
    near = (np.abs(first[:, None] - source.anchors[roles]) <= [96, 48]).all(axis=-1)
    selected = near.any(axis=1)
    first, second = first[selected], second[selected]
    candidate = fit_candidate(first, second, legacy, source.line, mask, source.mask)
    if candidate is None:
        return None

    fit = fit_similarity(legacy, candidate['points'])
    residuals = np.linalg.norm(fit.transform(first) - second, axis=1)
    inliers = (residuals < 2.5) & visible(mask, second) & visible(source.mask, first)
    support = near[selected][:, [roles.index(role) for role in combination.support]]
    candidate['support_min'] = int((support & inliers[:, None]).sum(axis=0).min())
    candidate['points'] = fit.transform(source.anchors[roles])
    candidate['fitted_points'] = candidate['points']
    return candidate


def predict_case(case, source, angle, target, mask, matches, match):
    choice = COMBINATIONS[case]
    roles = list(choice.roles)
    if match is not None:
        candidate = xfeat_candidate(match, source, mask, choice)
    elif case == 'three':
        candidate = choose(source.anchors[roles], source.line, *(value[roles] for value in matches), mask)
    else:
        candidate = choose_anchors(source.anchors[roles], source.line,
                                   *(value[roles] for value in matches), mask, roles=choice.roles)
    if candidate is None:
        return case, None, 'no_hypothesis'

    use_fitted = len(roles) > 2 and case != 'three'
    points = candidate['fitted_points' if use_fitted else 'points']
    selected = [roles.index(role) for role in choice.refine]
    fit = dict(candidate, points=points[selected])
    correction = rectify(source.anchors[list(choice.refine)], source.line, fit, angle, target)
    high_confidence = strong(candidate) and candidate.get('support_min', 4) >= 4
    return case, correction[0] if correction is not None else candidate['line'], (
        'strong_candidate' if high_confidence else 'weak_candidate')


def predict(executor, source, angle, target, mask, matches, match):
    score = partial(predict_case, source=source, angle=angle, target=target, mask=mask,
                    matches=matches, match=match)
    return executor.map(score, COMBINATIONS)


def score_real(model, source, samples, refs, device, use_xfeat, executor):
    result = []
    encoded = encode(model, [source.image], device)
    angle = groove_angle(source.image, source.line)
    for image, index, rank, gray, mask, inverse in samples:
        target = encode(model, [gray], device)
        match = model.match(encoded[0], target[0]) if use_xfeat else None
        matches = None if use_xfeat else [a[0] for a in infer(model, encoded, target, source.anchors[None], device)]
        ref = refs.get((image, index))
        for case, line, status in predict(executor, source, angle, gray, mask, matches, match):
            row = dict(case=case, image=image, index=index, rank=rank, status=status)
            if ref is not None:
                row['review_status'] = ref['status']
            if line is not None:
                original = transform(inverse, line)
                row['pred_original'] = original.tolist()
                if ref is not None:
                    row.update(line_errors(original, ref['reviewed_original_px']))
            result.append(row)
    return result


def score_synthetic(model, template, records, data, count, device, use_xfeat, executor):
    rng = np.random.default_rng(4137205)
    rows = []
    for start in range(0, count, 8):
        batch = []
        for pair in range(start, min(start + 8, count)):
            row = records[int(rng.integers(len(records)))]
            crop = data/'crops'/row['crop']
            image = read_gray(crop)
            mask = read_gray(data/'mask'/(crop.stem+'.png'))
            a, b = geometry(rng, 0.35), geometry(rng, 0.80)
            first, first_mask = appearance(warp(image, a, mode=cv2.BORDER_REFLECT_101), warp(mask, a), rng, False)
            second, second_mask = appearance(warp(image, b, mode=cv2.BORDER_REFLECT_101), warp(mask, b), rng, True)
            a_points = transform(a, template.anchors)
            if visible(first_mask, a_points).all() and visible(second_mask, transform(b, template.anchors)).all():
                batch.append((pair, Template(first, first_mask, a_points, transform(a, template.line)),
                              second, second_mask, transform(b, template.line)))
        if not batch:
            continue
        features_a = encode(model, [item[1].image for item in batch], device)
        features_b = encode(model, [item[2] for item in batch], device)
        queries = np.asarray([item[1].anchors for item in batch])
        matches = None if use_xfeat else infer(model, features_a, features_b, queries, device)
        for i, (pair, source, second, second_mask, truth) in enumerate(batch):
            match = model.match(features_a[i], features_b[i]) if use_xfeat else None
            points = None if use_xfeat else [value[i] for value in matches]
            angle = groove_angle(source.image, source.line)
            for case, line, status in predict(executor, source, angle, second, second_mask, points, match):
                row = dict(case=case, pair=pair, status=status)
                if line is not None:
                    row.update(line_errors(line, truth))
                rows.append(row)
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'template-image', 'annotation', 'reference', 'weights', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--cross-images', type=Path, required=True)
    parser.add_argument('--cross-boxes', type=Path, required=True)
    parser.add_argument('--backbone', default='resnet18')
    parser.add_argument('--xfeat', choices=('xfeat', 'xfeat-star'))
    parser.add_argument('--xfeat-repo', type=Path)
    parser.add_argument('--val-pairs', type=int, default=192)
    parser.add_argument('--test-pairs', type=int, default=256)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device = torch.device('cuda')
    if args.xfeat:
        from xfeat_registration import XFeatRegistration
        model = XFeatRegistration(args.xfeat_repo, args.weights, device, args.xfeat, 2048)
    else:
        model = (Matcher() if args.backbone == 'resnet18' else Matcher(backbone=args.backbone)).to(device).eval()
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    manifest = json.loads((args.data/'manifest.json').read_text())
    annotation = json.loads(args.annotation.read_text(encoding='utf-8-sig'))
    source = load_template(args.template_image, annotation, args.data, manifest)
    long = load_template(args.template_image, annotation, args.data, manifest, ('L_line1', 'R_line1'))
    source.anchors = np.vstack((source.anchors, long.anchors[-2:]))
    ref = {(row['image'], row['index']): dict(row, reviewed_original_px=np.asarray(row['reviewed_original_px']))
           for row in json.loads(args.reference.read_text())['records']}

    args.output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as executor:
        for split, pairs in (('val', args.val_pairs), ('test', args.test_pairs)):
            subset = [r for r in manifest['records'] if r['split'] == split and not r['partial'] and r['matched']]
            if args.smoke:
                subset, pairs = subset[:2], 8
            if not all(ref[(r['image'], r['index'])]['split'] == split for r in subset):
                raise ValueError(f'Reviewed reference must match the {split} split')
            real_rows = score_real(model, source, real_crops(args.data, subset, split), ref, device, args.xfeat, executor)
            write_rows(args.output/f'real-{split}.csv', real_rows)
            print(f'{split} real: {len(real_rows)} rows', flush=True)
            synthetic = score_synthetic(model, source, subset, args.data, pairs, device, args.xfeat, executor)
            write_rows(args.output/f'synthetic-{split}.csv', synthetic)
            print(f'{split} synthetic: {len(synthetic)} rows', flush=True)
        cross = cross_crops(args.cross_images, args.cross_boxes)
        if args.smoke:
            from itertools import islice
            cross = islice(cross, 2)
        cross_rows = score_real(model, source, cross, {}, device, args.xfeat, executor)
        write_rows(args.output/'cross-day.csv', cross_rows)
        print(f'cross-day: {len(cross_rows)} rows', flush=True)


if __name__ == '__main__':
    main()
