"""Fine-tune YOLO26n on prepared GMK horizontal-box labels."""

import argparse
import os
from pathlib import Path
import sys

import torch
from ultralytics import YOLO, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--device', default='0', help='Ultralytics device, e.g. 0 or cpu')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--amp-check-dir', type=Path, help='Directory with the Ultralytics AMP probe checkpoint')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--patience', type=int, default=18)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()
    data, weights, runs = args.data.resolve(), args.weights.resolve(), args.runs.resolve()
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        sys.exit('Invalid run name')
    if (runs / args.name).exists():
        sys.exit(f'Run exists: {runs / args.name}')
    for path in (data, weights):
        if not path.is_file():
            sys.exit(f'Missing input: {path}')
    if args.device != 'cpu' and not torch.cuda.is_available():
        sys.exit('CUDA unavailable')
    settings.update({'sync': False, 'datasets_dir': str(data.parent.parent)})
    # Keep the offline AMP probe checkpoint discoverable from the working directory.
    if args.amp_check_dir is not None:
        os.chdir(args.amp_check_dir)
    model = YOLO(str(weights), task='detect')
    model.train(data=str(data), device=args.device, project=str(runs), name=args.name,
                imgsz=args.imgsz, batch=args.batch, epochs=args.epochs, patience=args.patience,
                optimizer='AdamW', lr0=args.lr, lrf=0.15, cos_lr=True, warmup_epochs=2.0,
                workers=args.workers, cache=False, amp=not args.no_amp and args.device != 'cpu',
                seed=42, deterministic=True,
                mosaic=0.0, mixup=0.0, degrees=2.0, scale=0.12, translate=0.03,
                fliplr=0.5, flipud=0.0, hsv_s=0.3, hsv_v=0.25, plots=True, save=True)


if __name__ == '__main__':
    main()
