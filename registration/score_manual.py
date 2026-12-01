"""Score copied LabelMe reviews against independently drawn fourth-slot lines."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from optical_module_registration_baseline import decode_image, line_errors, read_annotation, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt-dir', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.predictions.open(encoding='utf-8-sig', newline='') as stream:
        predictions = {(r['image'], int(r['index'])): r for r in csv.DictReader(stream)}
    with (args.gt_dir/'module_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        items = list(csv.DictReader(stream))
    documents = {}
    rows = []
    for row in items:
        name = row['image']
        if name not in documents:
            path = args.gt_dir/Path(name).with_suffix('.json')
            documents[name] = read_annotation(path, decode_image(args.gt_dir/name), name)
        annotation = documents[name]
        group = row['group_id']
        lines = [s for s in annotation.shapes if s.label == 'c_line' and str(s.group) == group
                 and not s.has_model_score and not s.incomplete]
        prediction = predictions.get((name, int(row['gmk_shape'])), {})
        if len(lines) != 1:
            row['status'] = 'missing_or_ambiguous_manual_line'
        elif not prediction.get('pred_original'):
            row['status'] = 'no_prediction'
        else:
            row['status'] = 'scored'
            row.update(line_errors(np.asarray(json.loads(prediction['pred_original'])), lines[0].points))
        row['prediction_status'] = prediction.get('status')
        rows.append(row)

    keys = list(dict.fromkeys(k for row in rows for k in row))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'per_module.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    metric_names = [k for k in keys if 'error_' in k]
    groups = {'all': rows, 'third_row': [r for r in rows if r['module_top_to_bottom']=='3'],
              'test': [r for r in rows if r['source_set']=='test']}
    summary = {k: {'status': Counter(r['status'] for r in subset),
                   'metrics': {m: stats([r[m] for r in subset if m in r]) for m in metric_names}}
               for k, subset in groups.items()}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
