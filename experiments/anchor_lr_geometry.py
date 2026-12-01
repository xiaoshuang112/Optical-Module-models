"""Fit a similarity to candidate matches for two or five template anchors."""
from functools import lru_cache

import numpy as np

from train import visible


@lru_cache(maxsize=None)
def combinations(count, width):
    return np.indices((width,) * count).reshape(count, -1).T


def choose_anchors(anchors, line, points, coarse, cosine, concentration, mask):
    count, width = points.shape[:2]
    if count not in (2, 5):
        raise ValueError('Expected two or five ordered anchors')
    valid = visible(mask, points.reshape(-1, 2)).reshape(count, width)
    index = combinations(count, width)
    positions = np.arange(count)
    index = index[valid[positions, index].all(axis=1)]
    if not len(index):
        return None

    matches = points[positions, index].astype(float)
    if count == 5:
        index_ok = matches[:, 2, 1] - matches[:, 1, 1] >= 20
        left, upper, lower = matches[:, :3].transpose(1, 0, 2)
        u, v = upper - left, lower - left
        signed_area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        a, b = anchors[1:3] - anchors[0]
        index_ok &= signed_area * (a[0] * b[1] - a[1] * b[0]) > 0
        matches, index = matches[index_ok], index[index_ok]
    if not len(index):
        return None

    source_center = anchors.mean(axis=0)
    target_center = matches.mean(axis=1)
    x, y = (anchors - source_center).T
    u, v = (matches - target_center[:, None, :]).transpose(2, 0, 1)
    variance = (x*x + y*y).sum()
    if variance <= 0:
        return None
    a = (u*x + v*y).sum(axis=1) / variance
    b = (v*x - u*y).sum(axis=1) / variance
    scale = np.hypot(a, b)
    angle = np.degrees(np.arctan2(b, a))

    def project(xy):
        px, py = (np.asarray(xy) - source_center).T
        mapped_x = a[:, None]*px - b[:, None]*py + target_center[:, 0, None]
        mapped_y = b[:, None]*px + a[:, None]*py + target_center[:, 1, None]
        return np.stack((mapped_x, mapped_y), axis=-1)

    error = np.linalg.norm(project(anchors) - matches, axis=2)
    offsets = np.abs(project([[512, 128]])[:, 0] - [512, 128])
    keep = ((scale >= 0.80) & (scale <= 1.23) & (np.abs(angle) <= 12)
            & (offsets <= [125, 70]).all(axis=1) & (error.max(axis=1) <= 18))
    if not keep.any():
        return None
    quality = cosine[positions, index]
    weight = np.maximum(quality, 0.15)
    rms = np.sqrt((error**2 * weight).sum(axis=1) / weight.sum(axis=1))
    score = (np.log(np.maximum(coarse[positions, index], 1e-9)).mean(axis=1)
             + 2.2 * quality.mean(axis=1) - rms / 4 - 0.75 * np.abs(scale - 1))
    score[~keep] = -np.inf
    best = int(score.argmax())
    lines = project(line)
    distinct = keep & (np.linalg.norm(lines - lines[best], axis=2).max(axis=1) > 8)
    gap = float(score[best] - score[distinct].max()) if distinct.any() else None
    return dict(points=matches[best], fitted_points=project(anchors)[best], line=lines[best],
                rms=float(rms[best]), scale=float(scale[best]), rotation_deg=float(angle[best]),
                gap=gap, cosine_min=float(quality[best].min()),
                concentration_min=float(concentration[positions, index[best]].min()))
