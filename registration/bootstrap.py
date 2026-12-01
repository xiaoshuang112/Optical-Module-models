"""Build weakly supervised pairs using texture matches from training groups."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from optical_module_registration_baseline import ANCHORS, decode_image
from optical_module_registration_prelabel import Template
from prepare import transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data/'manifest.json').read_text())
    file = args.inputs/'template'/'optical_module_template_v1.jpg'
    model = Template(file, file.with_suffix('.json'))
    image = None
    last = None
    pairs = []
    cv2.setNumThreads(1)
    for r in manifest['records']:
        if r['split'] != 'train' or r['partial'] or not r['matched'] or r['original_status'] != 'candidate':
            continue
        if r['image'] != last:
            image = cv2.cvtColor(decode_image(args.inputs/'2026-11-17'/r['image']), cv2.COLOR_BGR2GRAY)
            last = r['image']
        try:
            fit, shapes, _ = model.propose(image, SimpleNamespace(points=np.asarray(r['box']).reshape(2, 2)), {})
        except ValueError:
            continue
        if min(shapes[k][1] for k in ANCHORS) < 0.78 or max(fit.errors) > 6:
            continue
        centers = np.array([shapes[k][0].mean(0) for k in ANCHORS])
        pairs.append(dict(crop=r['crop'], points=transform(np.asarray(r['transform']), centers).tolist(),
                          provenance='high_confidence_texture_pseudo_label'))
    output = args.data/'weak_pairs.json'
    output.write_text(json.dumps(pairs, indent=2))
    print(f'{len(pairs)} weakly supervised training crops')


if __name__ == '__main__':
    main()
