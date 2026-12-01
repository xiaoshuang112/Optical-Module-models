"""Test whether a position-dependent vertical offset helps reviewed overlays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from optical_module_registration_baseline import stats


KNOTS = (0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80)


def apply_offset(line, frame_height, roi_scale, calibration):
    """Apply a fitted ROI-pixel vertical correction to a line in original pixels."""
    points = np.asarray(line, dtype=float)
    y = points.mean(0)[1] / frame_height
    delta = calibration['gain_roi_px'] * max(0.0, y-calibration['knot'])
    return points + [0, min(delta, calibration['max_delta_roi_px']) / roi_scale]


def summarize(mid, endpoints, mask):
    return dict(mid_original_px=stats(mid[mask].tolist()),
                max_endpoint_original_px=stats(endpoints[mask].tolist()))


def fit(dataset):
    rows = [r for r in dataset['records'] if 'before_original_px' in r]
    sizes = {r['image']: r['size'] for r in dataset['images']}
    before = np.array([r['before_original_px'] for r in rows], dtype=float)
    reviewed = np.array([r['reviewed_original_px'] for r in rows], dtype=float)
    direct = np.linalg.norm(before-reviewed, axis=2).sum(1)
    reverse = np.linalg.norm(before-reviewed[:, ::-1], axis=2).sum(1)
    reviewed[reverse < direct] = reviewed[reverse < direct, ::-1]
    heights = np.array([sizes[r['image']][1] for r in rows])
    scale = np.array([r['transform'][0][0] for r in rows])
    position = before.mean(1)[:, 1]/heights
    target = (reviewed-before).mean(1)[:, 1]*scale
    splits = np.array([r['split'] for r in rows])
    training, validation = splits == 'train', splits == 'val'
    third = np.asarray([r['rank']==3 for r in rows])
    if not all(np.any(splits==s) for s in ('train', 'val', 'test')):
        raise ValueError('A fixed train, validation, and test split is required')
    for name in ('train', 'val', 'test'):
        groups = {r['group'] for r in rows if r['split']==name}
        if any(r['group'] in groups and r['split']!=name for r in rows):
            raise ValueError(f'Capture groups overlap with {name}')

    baseline_mid = np.linalg.norm((before-reviewed).mean(1), axis=1)
    baseline_end = np.linalg.norm(before-reviewed, axis=2).max(1)
    base_rank_mean = baseline_mid[validation & ~third].mean()
    trials = []
    scored = []
    for knot in KNOTS:
        basis = np.maximum(0, position-knot)
        gain = max(0., float(np.linalg.lstsq(basis[training, None], target[training], rcond=None)[0][0]))
        config = dict(knot=knot, gain_roi_px=gain,
                      max_delta_roi_px=float(np.max(basis[training]*gain)))
        lines = np.array([apply_offset(line, h, s, config)
                          for line, h, s in zip(before, heights, scale)])
        mid = np.linalg.norm((lines-reviewed).mean(1), axis=1)
        end = np.linalg.norm(lines-reviewed, axis=2).max(1)
        non_third_mean = float(mid[validation & ~third].mean())
        feasible = (mid[validation].mean() <= baseline_mid[validation].mean() and
                    non_third_mean <= base_rank_mean + 0.1)
        trial = dict(calibration=config, feasible=bool(feasible),
                     val_mid=summarize(mid, end, validation)['mid_original_px'],
                     val_non_third_mean=non_third_mean)
        trials.append(trial)
        if feasible:
            scored.append((trial['val_mid']['p95'], config, lines, mid, end))

    chosen = min(scored, key=lambda r:r[0], default=None)
    if chosen is not None and chosen[0] < np.percentile(baseline_mid[validation], 95):
        _, config, adjusted, adjusted_mid, adjusted_end = chosen
    else:
        config, adjusted, adjusted_mid, adjusted_end = None, before, baseline_mid, baseline_end
    table = []
    for i, row in enumerate(rows):
        table.append(dict(image=row['image'], index=row['index'], rank=row['rank'], split=row['split'],
                          reviewed_status=row['status'], original_mid_delta_px=baseline_mid[i],
                          calibrated_mid_delta_px=adjusted_mid[i],
                          original_endpoint_max_delta_px=baseline_end[i],
                          calibrated_endpoint_max_delta_px=adjusted_end[i],
                          candidate_original_px=adjusted[i].tolist()))
    results = {}
    for split in ('train', 'val', 'test'):
        subset = splits==split
        results[split] = {
            'all': {'original':summarize(baseline_mid, baseline_end, subset),
                    'calibrated':summarize(adjusted_mid, adjusted_end, subset)},
            'third_row': {'original':summarize(baseline_mid, baseline_end, subset & third),
                          'calibrated':summarize(adjusted_mid, adjusted_end, subset & third)},
        }
    return dict(calibration=config, fitted_to='reviewed_model_assisted_lines',
                scope='same_camera_and_crop_geometry', selection='val_only',
                validation_trials=trials, results=results), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report, rows = fit(json.loads(args.dataset.read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(report, indent=2))
    with (args.output/'per_module.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report['calibration'], indent=2))
    for split, result in report['results'].items():
        for group, methods in result.items():
            print(split, group, [(name, round(m['mid_original_px']['mean'],3),
                                  round(m['mid_original_px']['p95'],3))
                                 for name,m in methods.items()])


if __name__ == '__main__':
    main()
