"""Register one YOLO module box in an original image using the five-anchor ONNX."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from anchor_lr_experiment import Template, pose
from anchor_lr_geometry import choose_anchors
from grooves import groove_angle
from optical_module_registration_baseline import decode_image, template_data
from prepare import normalization, transform, warp
from train import visible


def load_five_anchor_template(image_path, annotation_path):
    image, anchors, line = template_data(image_path, annotation_path)
    doc = json.loads(annotation_path.read_text(encoding='utf-8-sig'))
    extra = []
    for label in ('L_line1', 'R_line'):
        shapes = [shape for shape in doc['shapes'] if shape['label'] == label]
        if len(shapes) != 1 or shapes[0]['shape_type'] != 'line':
            raise ValueError(f'Template must contain exactly one line named {label}')
        endpoints = np.asarray(shapes[0]['points'], dtype=float)
        if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all() or np.array_equal(*endpoints):
            raise ValueError(f'Invalid template line: {label}')
        extra.append(endpoints.mean(axis=0))
    height, width = image.shape[:2]
    matrix = normalization((0, 0, width, height), margin=0.025)
    # Match the grayscale PNG decoding used by the frozen test template.
    encoded, png = cv2.imencode('.png', warp(image, matrix))
    if not encoded:
        raise ValueError('Could not encode the normalized template')
    gray = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
    mask = warp(np.full((height, width), 255, np.uint8), matrix)
    anchors = transform(matrix, np.vstack((anchors, extra)))
    if not visible(mask, anchors).all() or anchors[-2, 0] >= anchors[-1, 0]:
        raise ValueError('All five template anchors must be visible, with L_line1 to the left of R_line')
    return Template(gray, mask, anchors, transform(matrix, line))


def open_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def candidates(session, template, target):
    return [value[0] for value in session.run(None, {
        'template': np.ascontiguousarray(template.image[None, None]),
        'target': np.ascontiguousarray(target[None, None]),
        'template_anchors': np.ascontiguousarray(template.anchors[None], dtype=np.float32),
    })]


def register_roi(session, template, target, mask, angle):
    matched = choose_anchors(template.anchors, template.line, *candidates(session, template, target), mask)
    return pose(matched, template.anchors, template.line, 'five', angle, target, 'lr')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('model', 'template-image', 'template-json', 'image'):
        parser.add_argument('--'+option, type=Path, required=True)
    parser.add_argument('--box', type=float, nargs=4, metavar='XYXY', required=True,
                        help='Module bounding box x1 y1 x2 y2 in original image pixels')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    template = load_five_anchor_template(args.template_image, args.template_json)
    session = open_session(args.model)
    angle = groove_angle(template.image, template.line)
    image = decode_image(args.image)
    height, width = image.shape[:2]
    x1, y1, x2, y2 = args.box
    if not np.isfinite(args.box).all() or max(0, x1) >= min(x2, width) or max(0, y1) >= min(y2, height):
        parser.error('--box must have positive area inside the target image')
    matrix = normalization(args.box)
    target = warp(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), matrix)
    mask = warp(np.full((height, width), 255, np.uint8), matrix)
    line, status = register_roi(session, template, target, mask, angle)
    points = None if line is None else transform(np.linalg.inv(matrix), line).tolist()
    print(json.dumps({'status': status, 'points': points}, allow_nan=False))


if __name__ == '__main__':
    main()
