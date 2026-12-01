"""Compute AP and inspect per-image detection errors on a prepared GMK split."""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from prepare import iou


THRESHOLDS = (0.10, 0.15, 0.25, 0.35, 0.50)


def measure(records, predictions, confidence):
    metrics = dict(tp=0, fp=0, fn=0, border_gt=0, border_tp=0)
    errors = []
    for row in records:
        pending = set(range(len(row['boxes'])))
        w, h = row['size']
        edge = {i for i, (x1, y1, x2, y2) in enumerate(row['boxes'])
                if min(x1, y1, w - x2, h - y2) <= 2.0}
        false = []
        for score, box in predictions[row['image']]:
            if score < confidence:
                break
            best_iou, index = max(((iou(box, row['boxes'][i]), i) for i in pending), default=(0., -1))
            if best_iou >= 0.5:
                pending.remove(index)
            else:
                false.append({'confidence': score, 'box': box})
        metrics['tp'] += len(row['boxes']) - len(pending)
        metrics['fn'] += len(pending)
        metrics['fp'] += len(false)
        metrics['border_gt'] += len(edge)
        metrics['border_tp'] += len(edge - pending)
        if pending or false:
            errors.append(dict(image=row['image'], missed=[row['boxes'][i] for i in sorted(pending)],
                               missed_border=len(pending & edge), spurious=false))
    tp, fp, fn = (metrics[key] for key in ('tp', 'fp', 'fn'))
    return dict(metrics, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--imgsz', type=int, required=True)
    parser.add_argument('--device', default='0', help='Ultralytics device, e.g. 0 or cpu')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--rect', action='store_true', help='Use rectangular instead of fixed square input')
    args = parser.parse_args()
    if not 0.01 <= args.conf <= 1:
        parser.error('--conf must be in [0.01, 1]')
    run, dataset = args.run.resolve(), args.dataset.resolve()
    input_mode = 'rect' if args.rect else 'square'
    destination = run / f'diagnostics-{args.split}-{input_mode}.json'
    if destination.exists():
        raise FileExistsError(destination)
    audit = json.loads((dataset / 'audit.json').read_text())
    records = [r for r in audit['records'] if r['split'] == args.split]
    images = [str(dataset / 'images' / args.split / r['image']) for r in records]
    weights = run / 'weights' / 'best.pt'
    model = YOLO(str(weights), task='detect')
    metrics = model.val(data=str(dataset / 'data.yaml'), split=args.split, imgsz=args.imgsz,
                        rect=args.rect, device=args.device, batch=4, workers=2, plots=True,
                        project=str(run / 'evaluation'), name=f'{args.split}-{input_mode}')
    predictions = {}
    for result in model.predict(images, stream=True, batch=4, imgsz=args.imgsz, device=args.device,
                                rect=args.rect, conf=0.01, verbose=False):
        scores = result.boxes.conf.cpu().tolist()
        locations = result.boxes.xyxy.cpu().tolist()
        predictions[Path(result.path).name] = sorted(zip(scores, locations), reverse=True)
    if set(predictions) != {r['image'] for r in records}:
        raise RuntimeError('Prediction filenames differ from the evaluation manifest')
    thresholds = sorted(set(THRESHOLDS) | {args.conf}) if args.split == 'val' else [args.conf]
    results = dict(weights=str(weights), split=args.split, imgsz=args.imgsz, rect=args.rect, images=len(records),
                   map50=metrics.box.map50, map75=metrics.box.map75, map50_95=metrics.box.map,
                   at_confidence={str(c): measure(records, predictions, c) for c in thresholds})
    destination.write_text(json.dumps(results, indent=2) + '\n')
    for entry in results['at_confidence'].values():
        entry.pop('errors')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
