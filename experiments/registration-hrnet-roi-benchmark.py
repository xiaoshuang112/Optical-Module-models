"""Repeat an interleaved single-ROI timing comparison with the template cached."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from evaluate import choose, infer, stats, tensor
from grooves import groove_angle, rectify
from train import Matcher, read_gray


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure(model, template, anchors, line, angle, gray, mask, device):
    start = perf_counter()
    target = model.encode(tensor([gray], device))
    synchronize(device)
    encoded = perf_counter()
    candidates = infer(model, template, target, anchors[None], device)
    matched = perf_counter()
    result = choose(anchors, line, *(v[0] for v in candidates), mask)
    rectify(anchors, line, result, angle, gray)
    end = perf_counter()
    return dict(
        target_encode_ms=1000 * (encoded - start),
        matching_ms=1000 * (matched - encoded),
        geometry_and_groove_ms=1000 * (end - matched),
        total_ms=1000 * (end - start),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--resnet18', type=Path, required=True)
    parser.add_argument('--hrnet_w18_small_s1', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    manifest = json.loads((args.data / 'manifest.json').read_text())
    anchors = np.asarray(manifest['anchors'])
    line = np.asarray(manifest['template_line'])
    template = read_gray(args.data / 'template.png')
    angle = groove_angle(template, line)
    if angle is None:
        raise ValueError('Cannot establish the template groove angle')
    records = [row for row in manifest['records'] if row['split'] == 'test' or row['regression']]
    images = [(read_gray(args.data / 'crops' / row['crop']),
               read_gray(args.data / 'mask' / (Path(row['crop']).stem + '.png')))
              for row in records]
    comparisons = {}
    for kind in ('cuda', 'cpu'):
        device = torch.device(kind)
        runs = {}
        for name, weights in [('resnet18', args.resnet18), ('hrnet_w18_small_s1', args.hrnet_w18_small_s1)]:
            model = Matcher(backbone=name).to(device).eval()
            model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
            features = model.encode(tensor([template], device))
            synchronize(device)
            for image, mask in images[:4]:
                measure(model, features, anchors, line, angle, image, mask, device)
            runs[name] = (model, features)
        durations = {name: [] for name in runs}
        for repeat in range(2):
            for index, (gray, mask) in enumerate(images):
                order = tuple(runs) if (index + repeat) % 2 == 0 else tuple(reversed(runs))
                for name in order:
                    model, features = runs[name]
                    durations[name].append(measure(model, features, anchors, line, angle, gray, mask, device))
        comparisons[kind] = {name: {key: stats([r[key] for r in rows]) for key in rows[0]}
                             for name, rows in durations.items()}

    args.output.write_text(json.dumps(comparisons, indent=2) + '\n')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
