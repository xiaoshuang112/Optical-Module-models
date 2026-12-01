"""Evaluate known transforms, independently labeled anchors and real review crops."""
import argparse
from collections import Counter
import csv
import itertools
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch

from optical_module_registration_baseline import line_errors, fit_similarity
from grooves import groove_angle, rectify
from prepare import SIZE, transform, warp
from train import Matcher, appearance, geometry, read_gray, visible
from xfeat_registration import XFeatRegistration, reliable


def choose(anchors, line, points, coarse, cosine, concentration, mask):
    """Return the best forward similarity with support on both sides."""
    hypotheses = []
    k = points.shape[1]
    for permutation in itertools.product(range(k), repeat=3):
        idx = (np.arange(3), permutation)
        target = points[idx].astype(float)
        if not visible(mask, target).all() or target[2, 1]-target[1, 1] < 20:
            continue
        weights = np.maximum(cosine[idx], 0.15)
        try:
            fit = fit_similarity(anchors, target)
        except ValueError:
            continue
        if not 0.80 <= fit.scale <= 1.23 or abs(fit.rotation_deg) > 12:
            continue
        if np.any(np.abs(fit.transform([512, 128])-[512, 128]) > [125, 70]):
            continue
        if fit.errors.max() > 18:
            continue
        rms = np.sqrt(np.average(fit.errors**2, weights=weights))
        score = (float(np.log(np.maximum(coarse[idx], 1e-9)).mean())
                 + 2.2*cosine[idx].mean() - rms/4 - 0.75*abs(fit.scale-1))
        hypotheses.append((score, fit, target, float(rms), cosine[idx], concentration[idx]))
    hypotheses.sort(key=lambda x: x[0], reverse=True)
    if not hypotheses:
        return None
    score, fit, target, rms, quality, sharpness = hypotheses[0]
    pred = fit.transform(line)
    gap = next((score-alt[0] for alt in hypotheses[1:]
                if np.linalg.norm(alt[1].transform(line)-pred, axis=1).max() > 8), None)
    return dict(points=target, line=pred, rms=float(rms), scale=fit.scale,
                rotation_deg=fit.rotation_deg, gap=gap, cosine_min=float(quality.min()),
                concentration_min=float(sharpness.min()))


def strong(candidate):
    if candidate and 'inlier_count' in candidate:
        return reliable(candidate)
    return bool(candidate is not None and candidate['rms'] <= 5 and candidate['cosine_min'] >= 0.50
                and (candidate['gap'] is None or candidate['gap'] >= 0.8))


def stats(numbers):
    a = np.asarray(numbers, dtype=float)
    if not len(a):
        return {'n': 0}
    return {'n': len(a), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def overlay(image, candidate, reference, title):
    canvas = cv2.copyMakeBorder(image, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def point(p):
        return tuple(np.rint(p+[0, 42]).astype(int))

    if reference is not None:
        cv2.line(canvas, *map(point, reference), (67, 220, 100), 2, cv2.LINE_AA)
    if candidate is not None:
        color = (51, 76, 255) if strong(candidate) else (0, 165, 255)
        cv2.line(canvas, *map(point, candidate['line']), color, 2, cv2.LINE_AA)
        for p, color in zip(candidate['points'], [(255, 130, 24), (28, 255, 65), (0, 215, 255)]):
            cv2.circle(canvas, point(p), 5, color, -1, cv2.LINE_AA)
    return canvas


def tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(images)[:, None])).to(device)


def infer(model, a, b, anchors, device, k=5):
    return [x.cpu().numpy() for x in model.candidates(
        a, b, torch.from_numpy(np.ascontiguousarray(anchors, dtype=np.float32)).to(device), k=k)]


def add_matcher_arguments(parser):
    parser.add_argument('--method', choices=('resnet18', 'xfeat', 'xfeat-star'), default='resnet18')
    parser.add_argument('--xfeat-repo', type=Path)
    parser.add_argument('--top-k', type=int, default=2048)


def load_matcher(args, device):
    if args.method == 'resnet18':
        model = Matcher().to(device).eval()
        model.load_state_dict(torch.load(args.weights, weights_only=True, map_location=device))
        return model
    if args.xfeat_repo is None or args.top_k <= 0:
        raise ValueError('XFeat requires --xfeat-repo and a positive --top-k')
    return XFeatRegistration(args.xfeat_repo, args.weights, device, args.method, args.top_k)


def propose_pairs(model, a, b, anchors, lines, masks, source_masks, device):
    if isinstance(model, XFeatRegistration):
        return [model.propose(feature_a, feature_b, src, line, mask, source_mask)
                for feature_a, feature_b, src, line, mask, source_mask
                in zip(a, b, anchors, lines, masks, source_masks)]
    results = infer(model, a, b, anchors, device)
    return [choose(src, line, *(v[i] for v in results), mask)
            for i, (src, line, mask) in enumerate(zip(anchors, lines, masks))]


def synthetic(model, data, records, anchors, line, device, pairs, use_grooves):
    rng = np.random.default_rng(4137205)
    rows = []
    for start in range(0, pairs, 8):
        items = []
        for _ in range(min(8, pairs-start)):
            r = records[int(rng.integers(len(records)))]
            image = read_gray(data/'crops'/r['crop'])
            mask = read_gray(data/'mask'/(Path(r['crop']).stem+'.png'))
            a, b = geometry(rng, 0.35), geometry(rng, 0.80)
            view_a, mask_a = appearance(warp(image, a, mode=cv2.BORDER_REFLECT_101), warp(mask, a), rng, False)
            view_b, mask_b = appearance(warp(image, b, mode=cv2.BORDER_REFLECT_101), warp(mask, b), rng, True)
            src, dst = transform(a, anchors), transform(b, anchors)
            items.append((view_a, view_b, src, dst, transform(a, line), transform(b, line),
                          mask_b, bool(visible(mask_a, src).all() and visible(mask_b, dst).all()), mask_a))
        a = model.encode(tensor([i[0] for i in items], device))
        b = model.encode(tensor([i[1] for i in items], device))
        candidates = propose_pairs(model, a, b, np.array([i[2] for i in items]),
                                   [i[4] for i in items], [i[6] for i in items],
                                   [i[8] for i in items], device)
        for candidate, (view_a, view_b, src, dst, line_a, truth, _, all_visible, _) in zip(candidates, items):
            revised = (rectify(src, line_a, candidate, groove_angle(view_a, line_a), view_b)
                       if use_grooves else None)
            row = dict(groove_refined=revised is not None, visible=all_visible, proposed=candidate is not None, strong=strong(candidate))
            if candidate is not None and all_visible:
                row.update(line_errors(revised[0] if revised is not None else candidate['line'], truth))
                row['anchor_mean_px'] = float(np.linalg.norm(candidate['points']-dst, axis=1).mean())
                row['raw_endpoint_max_error_px'] = line_errors(candidate['line'], truth)['endpoint_max_error_px']
            rows.append(row)
    return rows


def export_labels(inputs, output, rows):
    review = output/'labelme'
    review.mkdir()
    by_image = {}
    for r in rows:
        if r.get('pred_original') is not None and r['status'] in ('strong_candidate', 'weak_candidate'):
            by_image.setdefault(r['image'], []).append(r)
    for name, proposals in by_image.items():
        image_path = inputs/'2026-11-17'/name
        doc = json.loads(image_path.with_suffix('.json').read_text(encoding='utf-8-sig'))
        target = max((s.get('group_id') for s in doc['shapes'] if type(s.get('group_id')) is int), default=0)+1
        doc['checked'] = False
        doc['imagePath'] = name
        doc['imageData'] = None
        for r in proposals:
            box = doc['shapes'][r['index']-1]
            if box['group_id'] is None:
                box['group_id'] = target
                target += 1
            doc['shapes'].append(dict(label='c_line_pred', shape_type='line', group_id=box['group_id'],
                                      points=r['pred_original'], flags={}, review_status='pending',
                                      description=r['status']))
        shutil.copyfile(image_path, review/name)
        (review/Path(name).with_suffix('.json')).write_text(json.dumps(doc, ensure_ascii=False, indent=2))


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', default='val', choices=['val', 'test', 'all'])
    parser.add_argument('--pairs', type=int, default=160)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--export-labels', action='store_true')
    parser.add_argument('--groove-angle', action='store_true')
    add_matcher_arguments(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'overlays').mkdir()
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    model = load_matcher(args, device)
    manifest = json.loads((args.data/'manifest.json').read_text())
    anchors, line = np.asarray(manifest['anchors']), np.asarray(manifest['template_line'])
    records = [r for r in manifest['records'] if args.split == 'all' or r['split'] == args.split]
    if args.split == 'test':
        records += [r for r in manifest['records'] if r['regression'] and r['split'] != 'test']
    template = read_gray(args.data/'template.png')
    template_mask = read_gray(args.data/'template-mask.png') if args.method != 'resnet18' else None
    encoded = model.encode(tensor([template], device))
    template_angle = groove_angle(template, line) if args.groove_angle else None
    if args.groove_angle and template_angle is None:
        raise ValueError('Cannot establish the template groove angle')
    rows = []
    montage = []
    durations = []
    for r in records:
        crop = args.data/'crops'/r['crop']
        image = cv2.imread(str(crop))
        mask = read_gray(args.data/'mask'/(crop.stem+'.png'))
        inverse = np.linalg.inv(r['transform'])
        start = time.perf_counter()
        target = model.encode(tensor([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)], device))
        candidate, = propose_pairs(model, encoded, target, anchors[None], [line], [mask], [template_mask], device)
        revised = (rectify(anchors, line, candidate, template_angle,
                           cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) if args.groove_angle else None)
        if revised is not None:
            candidate['unrefined_delta_px'] = float(np.linalg.norm(revised[0]-candidate['line'], axis=1).max())
            candidate['line'], candidate['line_rotation_deg'], candidate['line_scale'] = revised
        durations.append(1000*(time.perf_counter()-start))
        reference = None
        row = {k: r[k] for k in ['image', 'rank', 'index', 'partial', 'matched', 'split',
                                     'original_status', 'original_reason', 'regression']}
        valid = strong(candidate)
        x0, y0, x1, y1 = r['crop_box']
        # This gate uses detector geometry and no annotation flag at inference time.
        row['detector_aspect'] = (x1-x0) / max(y1-y0, 1)
        row['status'] = ('detector_miss' if not r['matched'] else
                         'partial_review' if row['detector_aspect'] > 7 else
                         'strong_candidate' if valid else 'weak_candidate' if candidate else 'no_hypothesis')
        row['groove_refined'] = revised is not None
        row['strong_geometry'] = valid
        if r['anchors']:
            true = transform(np.asarray(r['transform']), r['anchors'])
            reference = fit_similarity(anchors, true).transform(line)
            if candidate:
                for n, error in enumerate(np.linalg.norm(transform(inverse, candidate['points']) - r['anchors'],
                                                         axis=1), 1):
                    row[f'p{n}_error_original_px'] = float(error)
                row['manual_anchor_line_proxy_mid_original_px'] = line_errors(
                    transform(inverse, candidate['line']), transform(inverse, reference))['mid_error_px']
        if r['gt']:
            reference = transform(np.asarray(r['transform']), r['gt'])
            if candidate:
                row.update(line_errors(transform(inverse, candidate['line']), np.asarray(r['gt'])))
        if candidate:
            row.update({k: v for k, v in candidate.items() if k not in ('points', 'line')})
            row['pred_original'] = transform(inverse, candidate['line']).tolist()
            row['candidate_anchors_original'] = transform(inverse, candidate['points']).tolist()
        title = f'{crop.stem}   {row["status"]}'
        if candidate:
            title += f'   rms={candidate["rms"]:.1f}'
            if 'inlier_count' in candidate:
                title += f'   inliers={candidate["inlier_count"]}/{candidate["match_count"]}'
            else:
                title += f'   sim={candidate["cosine_min"]:.2f}'
        view = overlay(image, candidate, reference, title)
        cv2.imwrite(str(args.output/'overlays'/crop.name), view)
        if r['regression'] or (r['rank'] == 3 and r['original_status']=='skipped'):
            montage.append(cv2.resize(view, (640, 186), interpolation=cv2.INTER_AREA))
        rows.append(row)

    if montage:
        for start in range(0, len(montage), 12):
            images = montage[start:start+12]
            if len(images) % 2:
                images.append(np.zeros_like(images[0]))
            cv2.imwrite(str(args.output/f'priority-{start//12+1}.jpg'),
                        np.vstack([np.hstack(images[i:i+2]) for i in range(0, len(images), 2)]))
    if args.export_labels:
        export_labels(args.inputs, args.output, rows)
    complete = [r for r in rows if not r['partial'] and (args.split == 'all' or r['split'] == args.split)]
    held_out = [r for r in records if r['split'] == args.split and not r['partial'] and r['matched']]
    synthetic_rows = synthetic(model, args.data, held_out, anchors, line, device, args.pairs, args.groove_angle)
    visible_synth = [r for r in synthetic_rows if r['visible']]
    synth_mid = [r['mid_error_px'] for r in visible_synth if r['proposed']]
    strong_mid = [r['mid_error_px'] for r in visible_synth if r['strong']]
    failed_before = [r for r in complete if r['original_status']=='skipped']
    summary = dict(
        checkpoint=str(args.weights), method=args.method,
        top_k=args.top_k if args.method != 'resnet18' else None,
        split=args.split, device=str(device), complete=len(complete),
        group_ids=sorted({r['group'] for r in records if args.split == 'all' or r['split'] == args.split}),
        real_complete_status=Counter(r['status'] for r in complete),
        real_third_row_status=Counter(r['status'] for r in complete if r['rank']==3),
        real_original_failure_status=Counter(r['status'] for r in failed_before),
        real_reference_partial=sum(r['partial'] for r in rows),
        real_partial_review=sum(r['status'] == 'partial_review' for r in rows),
        partial_candidate_count=sum(r['partial'] and r['status'].endswith('candidate') for r in rows),
        partial_strong_geometry_count=sum(r['partial'] and r['strong_geometry'] for r in rows),
        independent_line_count=sum(r['gt'] is not None for r in records),
        manual_anchor_count=sum(r['anchors'] is not None for r in records),
        manual_anchor_errors={f'p{n}': stats([r[f'p{n}_error_original_px'] for r in rows
                                             if f'p{n}_error_original_px' in r]) for n in (1, 2, 3)},
        manual_anchor_proxy_mid_original_px=stats([r['manual_anchor_line_proxy_mid_original_px'] for r in rows
                                                   if 'manual_anchor_line_proxy_mid_original_px' in r]),
        synthetic_visible=len(visible_synth), synthetic_total=len(synthetic_rows),
        synthetic_proposed=len(synth_mid), synthetic_strong=len(strong_mid),
        synthetic_strong_within_8px=sum(v <= 8 for v in strong_mid),
        synthetic_mid_px=stats(synth_mid), synthetic_strong_mid_px=stats(strong_mid),
        synthetic_endpoint_max_px=stats([r['endpoint_max_error_px'] for r in visible_synth if r['proposed']]),
        synthetic_raw_endpoint_max_px=stats([r['raw_endpoint_max_error_px'] for r in visible_synth if r['proposed']]),
        synthetic_strong_endpoint_max_px=stats([r['endpoint_max_error_px'] for r in visible_synth if r['strong']]),
        real_groove_refined=sum(r['groove_refined'] for r in complete),
        synthetic_groove_refined=sum(r['groove_refined'] for r in visible_synth),
        roi_runtime_ms=stats(durations[1:]),
    )
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    write_rows(args.output/'real.csv', rows)
    write_rows(args.output/'synthetic.csv', synthetic_rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
