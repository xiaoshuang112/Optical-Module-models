"""Check for a slot-pitch error using the two green bands at the module ends."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from grooves import groove_angle
from optical_module_registration_baseline import stats
from prepare import transform


PROBE_X = 512
PROFILE_DISAGREEMENT_PX = 11.0


def rail_positions(image, template_line):
    hsv = cv2.cvtColor(image[:, :164], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 62, 30), (94, 255, 255))
    _, _, boxes, centroids = cv2.connectedComponentsWithStats(green)
    candidates = [(point, box[4]) for box, point in zip(boxes[1:], centroids[1:])
                  if box[4] >= 600 and box[2] >= 65]
    upper = max((r for r in candidates if r[0][1] < 90), key=lambda r: r[1], default=None)
    lower = max((r for r in candidates if r[0][1] > 165), key=lambda r: r[1], default=None)
    if upper is None or lower is None:
        return None
    angle = groove_angle(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), template_line)
    if angle is None:
        return None
    return np.array([y-np.tan(angle)*(x-PROBE_X) for (x,y), _ in (upper, lower)])


def disputed_profiles(path):
    with path.open(encoding='utf-8-sig') as stream:
        return {
            row['crop']: float(row['profile_y']) for row in csv.DictReader(stream)
            if float(row['delta_y']) >= PROFILE_DISAGREEMENT_PX
            and float(row['profile_correlation']) >= 0.48
            and float(row['profile_peak_gap']) >= 0.04
        }


def audit(data, predictions, profiles, output):
    manifest = json.loads((data/'manifest.json').read_text())
    records = {(r['image'], r['index']): r for r in manifest['records']}
    line = np.asarray(manifest['template_line'])
    template_rails = rail_positions(cv2.imread(str(data/'template.png')), line)
    if template_rails is None:
        raise ValueError('Could not locate both green bands in the template')
    template_y = np.interp(PROBE_X, line[:, 0], line[:, 1])
    position = (template_y-template_rails[0]) / (template_rails[1]-template_rails[0])
    if not 0 < position < 1:
        raise ValueError('Template fourth slot falls outside the green bands')
    profiles = disputed_profiles(profiles)
    rows = []
    with predictions.open(encoding='utf-8-sig') as stream:
        for prediction in csv.DictReader(stream):
            if prediction['status'] not in ('strong_candidate', 'weak_candidate'):
                continue
            record = records[prediction['image'], int(prediction['index'])]
            name = record['crop']
            image = cv2.imread(str(data/'crops'/name))
            rails = rail_positions(image, line) if image is not None else None
            row = dict(crop=name, split=record['split'], old_status=record['original_status'],
                       model_status=prediction['status'], profile_y_roi_px=profiles.get(name),
                       audit_status='no_rail_reference')
            if rails is not None:
                reference = float(rails[0] + position*(rails[1]-rails[0]))
                endpoints = transform(np.asarray(record['transform']),
                                      json.loads(prediction['pred_original']))
                predicted = float(np.interp(PROBE_X, endpoints[:,0], endpoints[:,1]))
                distance = abs(predicted-reference)
                row.update(rail_reference_y_roi_px=reference, prediction_y_roi_px=predicted,
                           abs_delta_roi_px=distance, audit_status=(
                               'within_screening_band' if distance < PROFILE_DISAGREEMENT_PX
                               else 'review_rail_disagreement'))
                if name in profiles:
                    row['profile_abs_delta_roi_px'] = abs(profiles[name]-reference)
            rows.append(row)

    output.mkdir(parents=True, exist_ok=False)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (output/'per_module.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    groups = {
        'all': rows,
        'test': [r for r in rows if r['split'] == 'test'],
        'previously_missed': [r for r in rows if r['old_status'] == 'skipped'],
        'disputed_profile': [r for r in rows if r['profile_y_roi_px'] is not None],
    }
    summary = {
        'probe_x_roi_px': PROBE_X,
        'screening_band_roi_px': PROFILE_DISAGREEMENT_PX,
        'template_rail_y_roi_px': template_rails.tolist(),
        'groups': {
            label: {
                'outcomes': Counter(r['audit_status'] for r in group),
                'rail_to_model_roi_px': stats([r['abs_delta_roi_px'] for r in group
                                              if 'abs_delta_roi_px' in r]),
                'rail_to_profile_roi_px': stats([r['profile_abs_delta_roi_px'] for r in group
                                                if 'profile_abs_delta_roi_px' in r]),
            } for label, group in groups.items()
        },
    }
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    audit(args.data, args.predictions, args.profiles, args.output)


if __name__ == '__main__':
    main()
