"""Evaluate three-anchor and two-point similarity registration on LabelMe data."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np


ANCHORS = ('left_line', 'hole1', 'hole2')
FEATURES = (*ANCHORS, 'c_line')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
DEFAULT_EXCLUDE = '2026_11_17_0_4_50_658.jpg'
VISIBILITY_FLAGS = {'partial', 'truncated', 'occluded', 'incomplete', 'not_visible'}
METRICS = {
    'mid_error_px': '中点欧氏距离（px）',
    'endpoint_mean_error_px': '端点平均误差（px）',
    'endpoint_max_error_px': '端点最大误差（px）',
    'angle_error_deg': '方向角误差（°）',
    'length_error_percent': '长度相对误差（%）',
    'mid_perpendicular_error_px': '预测中点到真实直线（px）',
}
FIT_FIELDS = (
    'a', 'b', 'scale', 'rotation_deg', 'tx', 'ty', 'design_condition_number',
    'fit_rms_error_px', 'fit_max_error_px', 'fit_l_error_px', 'fit_r_error_px',
    'anchor_p1_error_px', 'anchor_p2_error_px', 'anchor_p3_error_px',
    'anchor_rms_error_px', 'anchor_max_error_px',
    'pred_ax', 'pred_ay', 'pred_bx', 'pred_by', 'pred_mx', 'pred_my', 'pred_angle_deg',
    *METRICS, 'gt_endpoints_swapped',
)
SAMPLE_FIELDS = (
    'image', 'annotation', 'instance_id', 'status', 'association',
    'image_width', 'image_height', 'json_width', 'json_height', 'scale_x', 'scale_y',
    'target_p1_x', 'target_p1_y', 'target_p2_x', 'target_p2_y', 'target_p3_x', 'target_p3_y',
    'gt_ax', 'gt_ay', 'gt_bx', 'gt_by',
    *FIT_FIELDS, *(f'two_point_{key}' for key in FIT_FIELDS),
)
SKIP_FIELDS = ('image', 'annotation', 'instance_id', 'status', 'reason', 'detail')
PERTURB_METRICS = ('mid_shift_px', 'endpoint_max_shift_px', 'angle_shift_deg',
                   'scale_change_abs', 'translation_shift_px', 'anchor_rms_error_px')
PERTURB_FIELDS = ('image', 'instance_id', 'anchor', 'label', 'axis', 'delta_px', 'status', 'detail',
                  *PERTURB_METRICS, *(f'two_point_{key}' for key in PERTURB_METRICS))


def visibility_flags(obj):
    flags = obj.get('flags') or {}
    return any(obj.get(key) is True or flags.get(key) is True for key in VISIBILITY_FLAGS)


@dataclass(frozen=True)
class Shape:
    index: int
    label: str
    group: int | str | None
    points: np.ndarray
    incomplete: bool = False
    has_model_score: bool = False


@dataclass(frozen=True)
class Annotation:
    filename: str
    declared_size: tuple[int, int]
    image_size: tuple[int, int]
    scale_xy: tuple[float, float]
    shapes: list[Shape]
    incomplete: bool


def decode_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def rectangle_vertices(points):
    if len(points) == 2:
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        points = np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]])
    if len(points) != 4:
        raise ValueError('Rectangle requires four vertices or two opposite corners')
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) <= 0:
        raise ValueError('Degenerate rectangle vertices')
    return hull.astype(float)


def parse_annotation(doc, image_size):
    declared_size = (doc.get('imageWidth'), doc.get('imageHeight'))
    if any(type(value) is not int or value <= 0 for value in declared_size):
        raise ValueError('imageWidth/imageHeight must be positive integers')
    if not isinstance(doc.get('shapes'), list):
        raise ValueError('Missing LabelMe shapes list')
    filename = doc.get('imagePath')
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError('Missing imagePath')
    filename = filename.replace('\\', '/').rsplit('/', maxsplit=1)[-1]
    scale = tuple(actual / declared for actual, declared in zip(image_size, declared_size))
    shapes = []
    for index, item in enumerate(doc['shapes']):
        label = item['label']
        if label not in (*FEATURES, 'gmk'):
            continue
        group = item.get('group_id')
        if group is not None and (type(group) not in (int, str) or group == ''):
            raise ValueError(f'Invalid group_id in shape {index}')
        points = np.asarray(item.get('points'), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f'Invalid points in {label} shape {index}')
        points *= scale
        if label in ('left_line', 'c_line'):
            if item.get('shape_type') != 'line' or len(points) != 2 or np.array_equal(*points):
                raise ValueError(f'{label} shape {index} must be a nonzero two-point line')
        else:
            if item.get('shape_type') != 'rectangle':
                raise ValueError(f'{label} shape {index} must be a rectangle')
            points = rectangle_vertices(points)
        shapes.append(Shape(index, label, group, points, visibility_flags(item), item.get('score') is not None))
    return Annotation(filename, declared_size, image_size, scale, shapes, visibility_flags(doc))


def read_annotation(path, image, image_name):
    doc = json.loads(path.read_text(encoding='utf-8-sig'))
    height, width = image.shape[:2]
    annotation = parse_annotation(doc, (width, height))
    if annotation.filename.casefold() != image_name.casefold():
        raise ValueError(f'imagePath points to {annotation.filename}, expected {image_name}')
    return annotation


def extract_anchors(shapes):
    return np.array([shapes['left_line'].points.mean(axis=0), *(
        cv2.minAreaRect(shapes[name].points.astype(np.float32))[0] for name in ANCHORS[1:]
    )])


def touches_border(shape, image_size):
    return bool(np.any(shape.points.min(axis=0) <= 0) or np.any(shape.points.max(axis=0) >= np.asarray(image_size) - 1))


def contains(box, shape):
    contour = box.points.astype(np.float32)
    return all(cv2.pointPolygonTest(contour, (float(x), float(y)), True) >= -0.001 for x, y in shape.points)


@dataclass
class Instance:
    identifier: str
    boxes: list[Shape] = field(default_factory=list)
    grouped: dict = field(default_factory=lambda: defaultdict(list))
    contained: dict = field(default_factory=lambda: defaultdict(list))
    ambiguous: set = field(default_factory=set)

    @property
    def choices(self):
        return {label: self.grouped.get(label) or self.contained.get(label, []) for label in FEATURES}

    @property
    def association(self):
        if not self.grouped:
            return 'unique_gmk'
        return 'group_id_and_unique_gmk' if any(self.contained) else 'group_id'


def associate_instances(annotation):
    """Use explicit group IDs first, then strict unique containment for ungrouped shapes."""
    instances, owners = {}, []
    for shape in annotation.shapes:
        if shape.group is not None:
            key = ('group', shape.group)
            instance = instances.setdefault(key, Instance(f'group_{shape.group}_shape{shape.index+1}'))
            if shape.label != 'gmk':
                instance.grouped[shape.label].append(shape)
        elif shape.label == 'gmk':
            key = ('box', shape.index)
            instance = instances.setdefault(key, Instance(f'gmk_{shape.index+1:02d}'))
        else:
            continue
        if shape.label == 'gmk':
            instance.boxes.append(shape)
            owners.append((shape, instance))
    unassigned = []
    for shape in annotation.shapes:
        if shape.label == 'gmk' or shape.group is not None:
            continue
        candidates = [instance for box, instance in owners if contains(box, shape)]
        if len(candidates) == 1:
            candidates[0].contained[shape.label].append(shape)
        elif len(candidates) > 1:
            for instance in candidates:
                instance.ambiguous.add(shape.label)
        else:
            unassigned.append(shape)
    return list(instances.values()), unassigned


def check_instance(instance, annotation):
    """Return selected features or a reason to exclude the instance."""
    choices = instance.choices
    if len(instance.boxes) > 1:
        return None, 'ambiguous_association', 'Multiple gmk boxes share the same group_id'
    ambiguous = [name for name, matches in choices.items() if len(matches) > 1 or
                 (name in instance.ambiguous and not instance.grouped.get(name))]
    if ambiguous:
        return None, 'ambiguous_association', ', '.join(ambiguous)
    features = {name: matches[0] for name, matches in choices.items() if matches}
    if annotation.incomplete or any(shape.incomplete or touches_border(shape, annotation.image_size)
                                    for shape in (*instance.boxes, *features.values())):
        return None, 'incomplete_visibility', 'Flagged incomplete or annotation touches the image edge'
    missing = [name for name in FEATURES if name not in features]
    if missing:
        return None, 'missing_labels', ', '.join(missing)
    if instance.boxes and not all(contains(instance.boxes[0], shape) for shape in features.values()):
        return None, 'group_geometry_mismatch', 'A grouped feature falls outside its gmk box'
    if features['c_line'].has_model_score:
        return None, 'ground_truth_provenance', 'c_line has a model score; independent human provenance required'
    return features, '', ''


@dataclass(frozen=True)
class Similarity:
    a: float
    b: float
    tx: float
    ty: float
    condition: float
    errors: np.ndarray

    @property
    def scale(self):
        return math.hypot(self.a, self.b)

    @property
    def rotation_deg(self):
        return math.degrees(math.atan2(self.b, self.a))

    def transform(self, points):
        return np.asarray(points) @ np.array([[self.a, self.b], [-self.b, self.a]]) + [self.tx, self.ty]


def cross2d(u, v):
    return float(u[0] * v[1] - u[1] * v[0])


def triangle_orientation(points):
    u, v = points[1:] - points[0]
    area2 = cross2d(u, v)
    reference = max(float(u @ u), float(v @ v))
    if abs(area2) <= 1e-12 * reference:
        raise ValueError('Degenerate anchor triangle')
    return math.copysign(1, area2)


def fit_similarity(source, target):
    """Solve [a,b,tx,ty] in the template-to-image direction without reflection."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.shape != target.shape or source.shape not in ((2, 2), (3, 2)):
        raise ValueError('Expected two or three ordered pairs of correspondences')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Non-finite anchors')
    if len(source) == 3 and triangle_orientation(source) != triangle_orientation(target):
        raise ValueError('Mirrored anchor order (opposite triangle orientation)')
    x, y = source.T
    design = np.zeros((2 * len(source), 4))
    design[0::2] = np.column_stack((x, -y, np.ones(len(x)), np.zeros(len(x))))
    design[1::2] = np.column_stack((y, x, np.zeros(len(x)), np.ones(len(x))))
    values, _, rank, singular = np.linalg.lstsq(design, target.ravel(), rcond=None)
    if rank != 4 or not np.isfinite(values).all() or math.hypot(*values[:2]) <= np.finfo(float).eps:
        raise ValueError('Degenerate similarity solution')
    a, b, tx, ty = map(float, values)
    pred = source @ np.array([[a, b], [-b, a]]) + [tx, ty]
    return Similarity(a, b, tx, ty, float(singular[0] / singular[-1]), np.linalg.norm(pred - target, axis=1))


def fit_two_point(source, target):
    return fit_similarity(np.vstack((source[0], source[1:].mean(axis=0))),
                          np.vstack((target[0], target[1:].mean(axis=0))))


def line_angle(points):
    dx, dy = points[1] - points[0]
    return math.degrees(math.atan2(dy, dx))


def angle_distance(pred_angle, gt_angle):
    return abs(((pred_angle - gt_angle + 90) % 180) - 90)


def line_errors(pred, gt):
    diff = gt[1] - gt[0]
    true_length = float(np.linalg.norm(diff))
    if true_length == 0:
        raise ValueError('Zero-length ground truth line')
    direct = np.linalg.norm(pred - gt, axis=1)
    swapped = np.linalg.norm(pred - gt[::-1], axis=1)
    reverse = bool(swapped.sum() < direct.sum())
    distances = swapped if reverse else direct
    mid = pred.mean(axis=0)
    return dict(mid_error_px=float(np.linalg.norm(mid - gt.mean(axis=0))),
                endpoint_mean_error_px=float(distances.mean()), endpoint_max_error_px=float(distances.max()),
                angle_error_deg=angle_distance(line_angle(pred), line_angle(gt)),
                length_error_percent=100 * abs(float(np.linalg.norm(pred[1]-pred[0])) / true_length - 1),
                mid_perpendicular_error_px=abs(cross2d(diff, mid-gt[0])) / true_length,
                gt_endpoints_swapped=reverse)


def fit_row(fit, pred, gt, source_anchors, target_anchors):
    reprojection = np.linalg.norm(fit.transform(source_anchors) - target_anchors, axis=1)
    mid = pred.mean(axis=0)
    result = dict(a=fit.a, b=fit.b, scale=fit.scale, rotation_deg=fit.rotation_deg,
                  tx=fit.tx, ty=fit.ty, design_condition_number=fit.condition,
                  fit_rms_error_px=float(np.sqrt(np.mean(fit.errors**2))),
                  fit_max_error_px=float(fit.errors.max()),
                  anchor_p1_error_px=float(reprojection[0]), anchor_p2_error_px=float(reprojection[1]),
                  anchor_p3_error_px=float(reprojection[2]),
                  anchor_rms_error_px=float(np.sqrt(np.mean(reprojection**2))),
                  anchor_max_error_px=float(reprojection.max()),
                  pred_ax=pred[0, 0], pred_ay=pred[0, 1], pred_bx=pred[1, 0], pred_by=pred[1, 1],
                  pred_mx=mid[0], pred_my=mid[1], pred_angle_deg=line_angle(pred))
    if len(fit.errors) == 2:
        result.update(fit_l_error_px=fit.errors[0], fit_r_error_px=fit.errors[1])
    return result | line_errors(pred, gt)


def evaluate(source_anchors, template_line, target_anchors, ground_truth):
    # Ground truth first enters the calculation after both fits have been solved.
    fit = fit_similarity(source_anchors, target_anchors)
    baseline = fit_two_point(source_anchors, target_anchors)
    pred = fit.transform(template_line)
    pred_two = baseline.transform(template_line)
    metrics = fit_row(fit, pred, ground_truth, source_anchors, target_anchors)
    two = fit_row(baseline, pred_two, ground_truth, source_anchors, target_anchors)
    return metrics | {f'two_point_{key}': value for key, value in two.items()}, pred, pred_two, fit, baseline


def perturbations(image, instance_id, source, target, line, fit, baseline):
    for i, label in enumerate(ANCHORS):
        for j, axis in enumerate(('x', 'y')):
            for delta in (-1, 1):
                changed = target.copy()
                changed[i, j] += delta
                row = dict(image=image, instance_id=instance_id, anchor=f'P{i+1}', label=label,
                           axis=axis, delta_px=delta, status='ok', detail='')
                try:
                    new_fit = fit_similarity(source, changed)
                    new_baseline = fit_two_point(source, changed)
                    for prefix, old, new in (('', fit, new_fit), ('two_point_', baseline, new_baseline)):
                        before, after = old.transform(line), new.transform(line)
                        values = dict(mid_shift_px=float(np.linalg.norm((after - before).mean(axis=0))),
                                      endpoint_max_shift_px=float(np.linalg.norm(after - before, axis=1).max()),
                                      angle_shift_deg=angle_distance(line_angle(after), line_angle(before)),
                                      scale_change_abs=abs(new.scale - old.scale),
                                      translation_shift_px=math.hypot(new.tx - old.tx, new.ty - old.ty),
                                      anchor_rms_error_px=float(np.sqrt(np.mean(new.errors**2))))
                        row.update({prefix + key: value for key, value in values.items()})
                except (ValueError, np.linalg.LinAlgError) as exc:
                    row.update(status='invalid', detail=str(exc))
                yield row


def safe_filename(text):
    return re.sub(r'[^\w.-]+', '_', text).strip('_.') or 'sample'


def render_view(image, instance=None, essentials=None):
    """Create a readable ROI preview while keeping computation in source coordinates."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = 0, 0, width, height
    if instance is not None:
        points = np.vstack([*essentials, *(box.points for box in instance.boxes)])
        lo, hi = points.min(axis=0), points.max(axis=0)
        pad = max(20., 0.1 * float((hi - lo).max()))
        x0, y0 = np.floor(np.clip(lo - pad, [0, 0], [width - 1, height - 1])).astype(int)
        x1, y1 = np.ceil(np.clip(hi + pad, [x0+1, y0+1], [width, height])).astype(int)
    patch = image[y0:y1, x0:x1]
    scale = min(1.0, 1440 / patch.shape[1], 920 / patch.shape[0])
    size = (max(1, round(patch.shape[1]*scale)), max(1, round(patch.shape[0]*scale)))
    output = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
    factors = np.array([size[0]/patch.shape[1], size[1]/patch.shape[0]])

    def xy(point):
        scaled = np.rint((np.asarray(point) - [x0, y0]) * factors).astype(int)
        return tuple(np.clip(scaled, -100000, 100000))

    return output, xy


def title_band(image, texts):
    band_width = max(image.shape[1], 960)
    height = 26 * len(texts) + 14
    canvas = np.full((image.shape[0]+height, band_width, 3), 28, dtype=np.uint8)
    canvas[height:, :image.shape[1]] = image
    for index, (text, color) in enumerate(texts):
        cv2.putText(canvas, text[:135], (12, 26*(index+1)), cv2.FONT_HERSHEY_SIMPLEX, .57, color, 1, cv2.LINE_AA)
    return canvas


WHITE = (238, 238, 238)
P_COLORS = ((255, 100, 0), (40, 215, 70), (0, 230, 250))
GT_COLOR = (40, 220, 60)
PRED_COLOR = (38, 38, 240)
TWO_COLOR = (0, 160, 255)


def draw_anchors(image, xy, anchors):
    for index, (point, color) in enumerate(zip(anchors, P_COLORS), 1):
        center = xy(point)
        cv2.circle(image, center, 8, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(image, center, 6, color, -1, cv2.LINE_AA)
        label_at = (center[0]+8, center[1]-7)
        cv2.putText(image, f'P{index}', label_at, cv2.FONT_HERSHEY_SIMPLEX, .52, (35, 35, 35), 3, cv2.LINE_AA)
        cv2.putText(image, f'P{index}', label_at, cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)


def draw_line(image, xy, line, color, width):
    cv2.line(image, xy(line[0]), xy(line[1]), color, width, cv2.LINE_AA)


def image_overlay(image, row, instance, anchors, gt, pred, baseline):
    canvas, xy = render_view(image, instance, (anchors, gt, pred, baseline))
    draw_line(canvas, xy, gt, GT_COLOR, 7)
    draw_line(canvas, xy, pred, PRED_COLOR, 3)
    for start in np.arange(0., 1., 0.05):
        delta = baseline[1]-baseline[0]
        span = np.array([baseline[0]+start*delta, baseline[0]+(start+0.025)*delta])
        draw_line(canvas, xy, span, TWO_COLOR, 2)
    cv2.circle(canvas, xy(gt.mean(axis=0)), 10, GT_COLOR, 2, cv2.LINE_AA)
    cv2.drawMarker(canvas, xy(pred.mean(axis=0)), PRED_COLOR, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
    draw_anchors(canvas, xy, anchors)
    return title_band(canvas, [
        (f'{Path(row["image"]).name} | {row["instance_id"]}', WHITE),
        (f'Three anchors  scale {row["scale"]:.5f}  rotation {row["rotation_deg"]:.3f} deg  '
         f'anchor RMS {row["anchor_rms_error_px"]:.3f} px', PRED_COLOR),
        (f'Midpoint error {row["mid_error_px"]:.3f} px  angle error {row["angle_error_deg"]:.3f} deg', PRED_COLOR),
        (f'Two-point midpoint {row["two_point_mid_error_px"]:.3f} px  '
         f'angle {row["two_point_angle_error_deg"]:.3f} deg (dashed)', TWO_COLOR),
        ('Manual c_line (green), midpoint (circle). Three-anchor midpoint (cross).', GT_COLOR),
    ])


def write_image(path, image):
    ok, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise OSError(f'Cannot encode {path}')
    buffer.tofile(path)


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    if not values:
        return dict(n=0, mean=None, median=None, p95=None, max=None)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), max=float(np.max(values)))


def summarize_sensitivity(rows):
    return {anchor: {prefix + kind: stats([
        row[prefix+kind] for row in rows if row['anchor'] == anchor and row['status'] == 'ok'
    ]) for prefix in ('', 'two_point_') for kind in PERTURB_METRICS} for anchor in ('P1', 'P2', 'P3')}


def template_data(image_path, json_path):
    image = decode_image(image_path)
    annotation = read_annotation(json_path, image, image_path.name)
    if annotation.declared_size != annotation.image_size:
        raise ValueError('Template JPG and JSON sizes must match')
    if any(sum(shape.label == label for shape in annotation.shapes) != 1 for label in FEATURES):
        raise ValueError('Template requires exactly one of each anchor and c_line')
    instances, unassigned = associate_instances(annotation)
    if len(instances) != 1 or unassigned:
        raise ValueError('Template labels must belong to one identifiable instance')
    features, reason, detail = check_instance(instances[0], annotation)
    if features is None:
        raise ValueError(f'Invalid template: {reason}: {detail}')
    return image, extract_anchors(features), features['c_line'].points


def render_template(image, anchors, line):
    view, xy = render_view(image)
    draw_line(view, xy, line, GT_COLOR, 3)
    draw_anchors(view, xy, anchors)
    return title_band(view, [('Template reference | Green: annotated fourth-slot center line', WHITE),
                             ('P1 left_line midpoint | P2 hole1 center | P3 hole2 center', WHITE)])


def render_unscored_anchors(image, instance, anchors):
    view, xy = render_view(image, instance, (anchors,))
    draw_anchors(view, xy, anchors)
    return title_band(view, [('Target annotation check | Missing independent c_line', WHITE),
                             ('Anchor centers only. Excluded from accuracy statistics.', WHITE)])


def worst_montage(paths):
    tiles = []
    for path in paths:
        image = decode_image(path)
        scale = min(700 / image.shape[1], 420 / image.shape[0], 1.0)
        size = tuple(max(1, round(length * scale)) for length in image.shape[1::-1])
        tile = np.full((430, 710, 3), 24, dtype=np.uint8)
        tile[5:5+size[1], 5:5+size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.full_like(tiles[-1], 24))
    return np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])


def report(summary, output):
    t = summary['template']
    count = summary['counts']
    n = count.get('instances_ok', 0)
    lines = [
        '# 光模块第四槽中心线恢复实验', '',
        f'模板 `{t["image"]}`，尺寸 {t["size"][0]} × {t["size"][1]}。目标目录 `{summary["data_dir"]}`。', '',
        f'扫描 {count.get("images", 0)} 张目标图、{count.get("annotation_files", 0)} 个 JSON，'
        f'配对 {count.get("paired_images", 0)} 张。排除 {count.get("excluded_images", 0)} 张，'
        f'有效实例 {n} 个。已解析且未排除的图中，{count.get("images_with_c_line", 0)} 张含 `c_line`，'
        f'{count.get("images_with_all_anchors", 0)} 张含三类锚点。'
        f'实际图片与 JSON 尺寸不同且已独立缩放 X、Y 的有 {count.get("rescaled_images", 0)} 张。', '',
        '[模板锚点和第四槽标注](template_reference.jpg) · [逐实例指标](per_sample.csv) · '
        '[跳过清单](skipped/skipped_samples.csv)', '',
        '| 模板点 | x（px） | y（px） |', '|---|---:|---:|',
    ]
    for name, (x, y) in zip(('P1', 'P2', 'P3', 'A0', 'B0'), t['anchors']+t['c_line']):
        lines.append(f'| {name} | {x:.3f} | {y:.3f} |')
    lines.extend(['', f'P1–P2 距离 {t["p1_p2_px"]:.2f} px，P2–P3 距离 {t["p2_p3_px"]:.2f} px。'
                  f'未中心化设计矩阵条件数为 {t["design_condition_number"]:.2f}，'
                  f'两点基线为 {t["two_point_design_condition_number"]:.2f}。'
                  '设计矩阵条件数受坐标原点与单位影响。下文用实际像素扰动衡量输出敏感性。', '',
                  '## 独立中心线误差', '',
                  '| 方案 | 指标 | N | Mean | Median | P95 | Max |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for method, label in [('three_anchor', '三锚点'), ('two_point', '两点 L→R')]:
        for metric, description in METRICS.items():
            entry = summary['metrics'][method][metric]
            values = ['—' if entry[k] is None else f'{entry[k]:.4f}' for k in ('mean', 'median', 'p95', 'max')]
            lines.append(f'| {label} | {description} | {entry["n"]} | ' + ' | '.join(values) + ' |')
    if n:
        lines.extend(['', '| 诊断项 | Mean | Median | P95 | Max |', '|---|---:|---:|---:|---:|'])
        for label, method, key in [
            ('三锚点 P1 误差（px）', 'three_anchor', 'anchor_p1_error_px'),
            ('三锚点 P2 误差（px）', 'three_anchor', 'anchor_p2_error_px'),
            ('三锚点 P3 误差（px）', 'three_anchor', 'anchor_p3_error_px'),
            ('三锚点 RMS（px）', 'three_anchor', 'anchor_rms_error_px'),
            ('三锚点最大残差（px）', 'three_anchor', 'anchor_max_error_px'),
            ('两点映射后的三个原始锚点 RMS（px）', 'two_point', 'anchor_rms_error_px'),
            ('两点 L/R 拟合 RMS（px）', 'two_point', 'fit_rms_error_px'),
        ]:
            entry = summary['metrics'][method][key]
            values = ' | '.join(f'{entry[k]:.4f}' for k in ('mean', 'median', 'p95', 'max'))
            lines.append(f'| {label} | {values} |')
        lines.extend(['', '两点 L/R 的拟合残差没有额外自由度。两种方案的精度比较以独立 `c_line` 为准。', '',
                      '| 最差样本 | 三锚点中点误差（px） | 两点中点误差（px） |', '|---|---:|---:|'])
        for row in summary['worst_midpoint']:
            lines.append(f'| [{row["instance_id"]} / {row["image"]}]({row["overlay"]}) | '
                         f'{row["mid_error_px"]:.3f} | {row["two_point_mid_error_px"]:.3f} |')
        lines.extend(['', '[最差样本汇总图](worst_samples.jpg)'])
    else:
        lines.extend(['', '当前没有可与独立人工 `c_line` 比较的目标实例。表中的空值表示缺少测量，'
                      '因此没有逐实例精度叠加图或最差样本排名。'])

    lines.extend(['', '## 单锚点 ±1 px 扰动', '',
                  '固定模板，对目标对应点的 X 或 Y 每次只改一个坐标，分别计算 +1 px 和 −1 px。'
                  '以下用模板自身坐标作为无扰动的参考目标，衡量数值敏感性。', '',
                  '| 扰动锚点 | 三锚点最大中点位移（px） | 两点最大中点位移（px） | 三锚点最大方向变化（°） | 两点最大方向变化（°） |',
                  '|---|---:|---:|---:|---:|'])
    for anchor, values in summary['sensitivity']['template_self_check'].items():
        values_to_write = [values[metric]['max'] for metric in ('mid_shift_px', 'two_point_mid_shift_px',
                                                                'angle_shift_deg', 'two_point_angle_shift_deg')]
        lines.append(f'| {anchor} | ' + ' | '.join(f'{value:.4f}' for value in values_to_write) + ' |')
    lines.extend(['', '[模板 12 次扰动明细](template_perturbations.csv) · '
                  '[真实目标扰动明细](per_sample_perturbations.csv)', '', '## 跳过记录', ''])
    for reason, total in summary['skips_by_reason'].items():
        lines.append(f'- `{reason}` 共 {total} 条。')
    for path in summary['anchor_only_previews']:
        lines.append(f'- [已有锚点、缺少独立中心线的目标图]({path})')
    lines.extend(['', '## 结论', ''])
    if n:
        three = summary['metrics']['three_anchor']['mid_error_px']
        two = summary['metrics']['two_point']['mid_error_px']
        lines.append(f'三锚点与两点中点误差中位数分别为 {three["median"]:.4f} 和 {two["median"]:.4f} px，'
                     f'P95 分别为 {three["p95"]:.4f} 和 {two["p95"]:.4f} px。'
                     '应结合端点、角度、偏离直线距离和最差样本判断是否符合使用要求。')
        if n < 30:
            lines.append('有效实例少于计划的 30–50 个。建议补足跨原图的独立标注后再评估学习式配准。')
        else:
            lines.append('建议先以应用允许的像素和角度偏差验收几何基线。通过后可进入学习式配准试验。')
    else:
        lines.append('本次资料只能验证模板解析和计算流程。三锚点方案的实图精度及相对两点基线的优劣仍无数据可判定。'
                     '暂缓进入学习式配准。先独立标注 30–50 个分布在不同原图上的完整实例，复跑本工具。')
    lines.extend(['', '距离单位为目标原图像素。此次实验未使用相机到机器人 Base 的标定映射。'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


SAMPLE_ERRORS = (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError,
                 cv2.error, np.linalg.LinAlgError)


def run_experiment(template_image, template_json, data_dir, output, exclude_images=()):
    reference, source_anchors, template_line = template_data(template_image, template_json)
    identity = fit_similarity(source_anchors, source_anchors)
    identity_two = fit_two_point(source_anchors, source_anchors)
    template_trials = list(perturbations(template_image.name, 'template_reference', source_anchors,
                                         source_anchors, template_line, identity, identity_two))
    if not data_dir.is_dir():
        raise ValueError(f'Target directory does not exist: {data_dir}')
    if output == data_dir or output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'Output directory must be new or empty: {output}')
    image_groups = defaultdict(list)
    annotations = []
    for path in sorted(data_dir.rglob('*')):
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            image_groups[(path.parent, path.stem.casefold())].append(path)
        elif path.suffix.lower() == '.json':
            annotations.append(path)
    counts = Counter(images=sum(map(len, image_groups.values())), annotation_files=len(annotations))
    overlay_dir = output / 'overlays'
    skipped_dir = output / 'skipped'
    overlay_dir.mkdir(parents=True)
    skipped_dir.mkdir()
    write_image(output/'template_reference.jpg', render_template(reference, source_anchors, template_line))
    excluded = {name.casefold() for name in (*exclude_images, DEFAULT_EXCLUDE, template_image.name)}
    skipped, rows, trials, previews, paired, ranking = [], [], [], [], set(), []
    label_frequency = Counter()

    def skip(image, label, instance_id, reason, detail='', status='skipped'):
        skipped.append(dict(image=image, annotation=label, instance_id=instance_id,
                            status=status, reason=reason, detail=detail))

    for label_path in annotations:
        label_rel = label_path.relative_to(data_dir).as_posix()
        matches = image_groups.get((label_path.parent, label_path.stem.casefold()), [])
        if len(matches) != 1:
            reason = 'ambiguous_image_pairing' if matches else 'missing_image'
            skip('', label_rel, '', reason, ', '.join(path.name for path in matches))
            paired.update(matches)
            continue
        image_path = matches[0]
        image_rel = image_path.relative_to(data_dir).as_posix()
        if image_path in paired:
            skip(image_rel, label_rel, '', 'duplicate_annotation_file')
            continue
        paired.add(image_path)
        counts['paired_images'] += 1
        if image_path.name.casefold() in excluded or image_path.resolve() == template_image.resolve():
            counts['excluded_images'] += 1
            skip(image_rel, label_rel, '', 'excluded_template_or_source')
            continue
        try:
            image = decode_image(image_path)
            annotation = read_annotation(label_path, image, image_path.name)
        except SAMPLE_ERRORS as exc:
            skip(image_rel, label_rel, '', 'invalid_image_or_annotation', str(exc), 'invalid')
            continue
        counts['parsed_images'] += 1
        counts['rescaled_images'] += int(annotation.declared_size != annotation.image_size)
        types = Counter(shape.label for shape in annotation.shapes)
        label_frequency.update(types)
        counts['images_with_c_line'] += int('c_line' in types)
        counts['images_with_all_anchors'] += int(all(name in types for name in ANCHORS))
        instances, unassigned = associate_instances(annotation)
        counts['candidate_instances'] += len(instances)
        if unassigned:
            detail = ', '.join(f'{shape.label}[{shape.index+1}]' for shape in unassigned)
            skip(image_rel, label_rel, '', 'unassigned_shapes', detail)
        if not instances and not unassigned:
            skip(image_rel, label_rel, '', 'no_registration_labels')
        for instance in instances:
            features, why, detail = check_instance(instance, annotation)
            if features is None:
                skip(image_rel, label_rel, instance.identifier, why, detail)
                if why == 'missing_labels' and detail == 'c_line' and len(previews) < 6:
                    selected_anchors = {name: instance.choices[name][0] for name in ANCHORS}
                    anchor_preview = render_unscored_anchors(image, instance, extract_anchors(selected_anchors))
                    path = skipped_dir / f'anchor_only_{len(previews)+1:02d}_{safe_filename(image_path.stem)}.jpg'
                    write_image(path, anchor_preview)
                    previews.append(path.relative_to(output).as_posix())
                continue
            try:
                target = extract_anchors(features)
                gt = features['c_line'].points
                metrics, pred, pred_two, fit, baseline = evaluate(source_anchors, template_line, target, gt)
            except SAMPLE_ERRORS as exc:
                skip(image_rel, label_rel, instance.identifier, 'invalid_geometry', str(exc), 'invalid')
                continue
            row = dict(image=image_rel, annotation=label_rel, instance_id=instance.identifier, status='ok',
                       association=instance.association, image_width=annotation.image_size[0],
                       image_height=annotation.image_size[1], json_width=annotation.declared_size[0],
                       json_height=annotation.declared_size[1], scale_x=annotation.scale_xy[0],
                       scale_y=annotation.scale_xy[1], gt_ax=gt[0, 0], gt_ay=gt[0, 1], gt_bx=gt[1, 0], gt_by=gt[1, 1])
            for i, point in enumerate(target, 1):
                row[f'target_p{i}_x'], row[f'target_p{i}_y'] = point
            row.update(metrics)
            overlay_name = f'{len(rows)+1:04d}_{safe_filename(image_path.stem)}_{safe_filename(instance.identifier)}.jpg'
            overlay_path = overlay_dir / overlay_name
            write_image(overlay_path, image_overlay(image, row, instance, target, gt, pred, pred_two))
            ranking.append({key: row[key] for key in ('image', 'instance_id', 'mid_error_px', 'two_point_mid_error_px')}
                           | {'overlay': overlay_path.relative_to(output).as_posix()})
            rows.append(row)
            trials.extend(perturbations(image_rel, instance.identifier, source_anchors, target,
                                        template_line, fit, baseline))
    for images in image_groups.values():
        for path in images:
            if path not in paired:
                skip(path.relative_to(data_dir).as_posix(), '', '', 'missing_annotation')
    counts['instances_ok'] = len(rows)
    counts['skipped_entries'] = sum(row['status'] == 'skipped' for row in skipped)
    counts['invalid_entries'] = sum(row['status'] == 'invalid' for row in skipped)
    reasons = Counter(row['reason'] for row in skipped)
    worst = sorted(ranking, key=lambda r: max(r['mid_error_px'], r['two_point_mid_error_px']), reverse=True)[:6]
    if worst:
        write_image(output/'worst_samples.jpg', worst_montage([output/row['overlay'] for row in worst]))
    summarized_keys = (*METRICS, 'anchor_p1_error_px', 'anchor_p2_error_px', 'anchor_p3_error_px',
                       'anchor_rms_error_px', 'anchor_max_error_px', 'fit_rms_error_px', 'fit_max_error_px',
                       'design_condition_number')
    summary = dict(
        data_dir=str(data_dir), counts=dict(counts), skipped_reasons_scope='image, instance, or unassigned group',
        label_frequency=dict(label_frequency), excluded_images=sorted(excluded),
        skips_by_reason=dict(sorted(reasons.items())), evaluation_available=bool(rows),
        template=dict(image=str(template_image), annotation=str(template_json),
                      size=list(reference.shape[1::-1]), anchors=source_anchors.tolist(), c_line=template_line.tolist(),
                      p1_p2_px=float(np.linalg.norm(source_anchors[1] - source_anchors[0])),
                      p2_p3_px=float(np.linalg.norm(source_anchors[2] - source_anchors[1])),
                      design_condition_number=identity.condition, two_point_design_condition_number=identity_two.condition,
                      self_fit_rms_px=float(np.sqrt(np.mean(identity.errors**2)))),
        metrics={method: {key: stats([row[prefix+key] for row in rows]) for key in summarized_keys}
                 for method, prefix in (('three_anchor', ''), ('two_point', 'two_point_'))},
        sensitivity=dict(template_self_check=summarize_sensitivity(template_trials),
                         evaluated_targets=summarize_sensitivity(trials),
                         invalid_target_trials=sum(row['status'] != 'ok' for row in trials)),
        worst_midpoint=worst, anchor_only_previews=previews,
    )
    write_csv(output/'per_sample.csv', SAMPLE_FIELDS, rows)
    write_csv(skipped_dir/'skipped_samples.csv', SKIP_FIELDS, skipped)
    write_csv(output/'template_perturbations.csv', PERTURB_FIELDS, template_trials)
    write_csv(output/'per_sample_perturbations.csv', PERTURB_FIELDS, trials)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    report(summary, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template-image', type=Path, required=True)
    parser.add_argument('--template-json', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--exclude-image', action='append', default=[], help='Additional image basename to exclude')
    args = parser.parse_args()
    try:
        result = run_experiment(args.template_image.resolve(), args.template_json.resolve(),
                                args.data_dir.resolve(), args.output_dir.resolve(), args.exclude_image)
    except SAMPLE_ERRORS as exc:
        sys.exit(f'Experiment failed: {exc}')
    if not result['evaluation_available']:
        print('No eligible target instances; registration accuracy could not be measured.', file=sys.stderr)
    print(json.dumps(result['counts'], ensure_ascii=False, sort_keys=True))
    print(args.output_dir.resolve()/'report.md')


if __name__ == '__main__':
    main()
