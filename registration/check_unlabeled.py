"""Run detection and registration on images from an unlabeled acquisition batch."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from audit_rails import PROBE_X, rail_positions
from evaluate import choose, infer, overlay, strong, tensor
from grooves import groove_angle, rectify
from optical_module_registration_baseline import decode_image, stats, write_image
from prepare import normalization, transform, warp
from train import BACKBONES, Matcher


def check(args):
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector = YOLO(args.detector)
    model = Matcher(backbone=args.backbone).to(device).eval()
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    manifest = json.loads((args.data/'manifest.json').read_text())
    line, anchors = np.asarray(manifest['template_line']), np.asarray(manifest['anchors'])
    template = cv2.imread(str(args.data/'template.png'))
    gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    encoded = model.encode(tensor([gray_template], device))
    angle = groove_angle(gray_template, line)
    band = rail_positions(template, line)
    if angle is None or band is None:
        raise ValueError('Cannot locate the required structures in the template')
    fraction = (np.interp(PROBE_X, line[:, 0], line[:, 1])-band[0])/(band[1]-band[0])

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'overlays').mkdir()
    (args.output/'crops').mkdir()
    rows, frame_counts, times = [], [], []
    for path in sorted(args.images.glob('*.jpg')):
        image = decode_image(path)
        height, width = image.shape[:2]
        start = time.perf_counter()
        result = detector.predict(image, imgsz=1280, conf=0.25, device=str(device), verbose=False)[0]
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        source_mask = np.full((height, width), 255, np.uint8)
        local = []
        for rank, index in enumerate(np.argsort((boxes[:, 1]+boxes[:,3])/2), 1):
            box = boxes[index].astype(float)
            x0, y0, x1, y1 = box
            aspect = (x1-x0)/max(y1-y0, 1)
            border = min(x0, y0, width-x1, height-y1) < 6
            row = dict(image=path.name, rank=rank, detector_conf=float(confidences[index]),
                       box=box.tolist(), aspect=aspect, touches_border=bool(border),
                       status='partial_review' if aspect > 7 or border else 'no_hypothesis')
            candidate = reference = None
            if row['status'] != 'partial_review':
                matrix = normalization(box)
                crop = warp(image, matrix)
                mask = warp(source_mask, matrix)
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                target = model.encode(tensor([gray], device))
                available = infer(model, encoded, target, anchors[None], device)
                candidate = choose(anchors, line, *(v[0] for v in available), mask)
                revision = rectify(anchors, line, candidate, angle, gray)
                rail = rail_positions(crop, line)
                if candidate is not None:
                    if revision is not None:
                        candidate['line'] = revision[0]
                        row['axis_refined'] = True
                    row['status'] = 'strong_candidate' if strong(candidate) else 'weak_candidate'
                    row['pred_original'] = transform(np.linalg.inv(matrix), candidate['line']).tolist()
                    if rail is not None:
                        expected = rail[0] + fraction*(rail[1]-rail[0])
                        modeled = np.interp(PROBE_X, candidate['line'][:, 0], candidate['line'][:, 1])
                        row['rail_disagreement_roi_px'] = float(abs(expected-modeled))
                        reference = candidate['line'] + [0, expected-modeled]
                title = f'{path.stem}-{rank} {row["status"]}'
                if 'rail_disagreement_roi_px' in row:
                    title += f' rail delta={row["rail_disagreement_roi_px"]:.1f}px'
                local.append((rank, crop, candidate, reference, title))
            rows.append(row)
        frame_counts.append({'image':path.name,'detections':len(boxes)})
        times.append(1000*(time.perf_counter()-start))
        for rank, crop, candidate, reference, title in local:
            view = overlay(crop, candidate, reference, title)
            write_image(args.output/'crops'/f'{path.stem}-{rank}.jpg',view)
        grid = cv2.resize(image, (950, round(height*950/width)), interpolation=cv2.INTER_AREA)
        frame_rows = rows[-len(boxes):] if len(boxes) else []
        factor = 950/width
        for row in frame_rows:
            box = np.rint(np.asarray(row['box'])*factor).astype(int)
            color = ((43, 180, 55) if row['status']=='strong_candidate' else
                     (0, 165, 255) if row['status']=='weak_candidate' else (150, 145, 155))
            cv2.rectangle(grid, tuple(box[:2]), tuple(box[2:]), color, 2)
            cv2.putText(grid, str(row['rank']), (box[0]+5, box[1]+16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.67, color, 2, cv2.LINE_AA)
            if 'pred_original' in row:
                first, last = [tuple(point) for point in np.rint(
                    np.asarray(row['pred_original'])*factor).astype(int)]
                cv2.line(grid, first, last, (25, 65, 245), 2, cv2.LINE_AA)
        write_image(args.output/'overlays'/path.name, grid)

    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output/'per_detection.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    cross = [r for r in rows if 'rail_disagreement_roi_px' in r]
    summary = dict(
        images=frame_counts, status=Counter(r['status'] for r in rows),
        rail_agreement_roi_px=stats([r['rail_disagreement_roi_px'] for r in cross]),
        rail_disagreements_over_11_roi_px=[r for r in cross if r['rail_disagreement_roi_px']>11],
        model_time_per_frame_ms=stats(times[1:]), device=str(device),
    )
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'images', 'detector', 'weights', 'output'):
        parser.add_argument('--'+option, type=Path, required=True)
    parser.add_argument('--backbone', choices=BACKBONES, default='resnet18')
    check(parser.parse_args())


if __name__ == '__main__':
    main()
