"""Fit a template-to-ROI similarity using frozen XFeat correspondences."""
import importlib
import sys

import cv2
import numpy as np
import torch

from train import visible


class XFeatRegistration:
    def __init__(self, repository, weights, device, method, top_k):
        repository = repository.resolve()
        if not (repository / 'modules' / 'xfeat.py').is_file():
            raise ValueError('Point --xfeat-repo to a checkout of verlab/accelerated_features')
        # Upstream's internal imports use the checkout's top-level "modules" package.
        sys.path.insert(0, str(repository))
        try:
            xfeat = importlib.import_module('modules.xfeat').XFeat
        finally:
            sys.path.pop(0)
        self.model = xfeat(weights=None, top_k=top_k).to(device).eval()
        self.model.dev = device
        self.model.net.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
        self.semi_dense = method == 'xfeat-star'

    def encode(self, images):
        images = images.float() / 255
        if not self.semi_dense:
            return self.model.detectAndCompute(images)
        batch = self.model.detectAndComputeDense(images)
        return [{key: value[i:i+1] for key, value in batch.items()} for i in range(len(images))]

    def match(self, source, target):
        if self.semi_dense:
            pairs = self.model.batch_match(source['descriptors'], target['descriptors'])
            points = self.model.refine_matches(source, target, pairs, 0).cpu().numpy()
            return points[:, :2], points[:, 2:]
        if not len(source['keypoints']) or not len(target['keypoints']):
            return np.empty((0, 2)), np.empty((0, 2))
        i, j = self.model.match(source['descriptors'], target['descriptors'], min_cossim=-1)
        return source['keypoints'][i].cpu().numpy(), target['keypoints'][j].cpu().numpy()

    def propose(self, source, target, anchors, line, mask, source_mask):
        first, second = self.match(source, target)
        return fit_candidate(first, second, anchors, line, mask, source_mask)


def fit_candidate(first, second, anchors, line, mask, source_mask):
    keep = visible(mask, second)
    if source_mask is not None:
        keep &= visible(source_mask, first)
    first, second = first[keep], second[keep]
    if len(first) < 4:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(first, second, method=cv2.RANSAC,
                                                ransacReprojThreshold=2.5, maxIters=2000,
                                                confidence=0.995, refineIters=10)
    if matrix is None or not np.isfinite(matrix).all():
        return None

    linear, shift = matrix[:, :2], matrix[:, 2]
    scale = float(np.hypot(*linear[:, 0]))
    rotation = float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
    center = np.array([512, 128])
    points = anchors @ linear.T + shift
    if (not 0.80 <= scale <= 1.23 or abs(rotation) > 12
            or np.any(np.abs(center @ linear.T + shift - center) > [125, 70])
            or not visible(mask, points).all() or points[2, 1] - points[1, 1] < 20):
        return None

    support = inliers.ravel().astype(bool)
    first_inliers = first[support]
    if len(first_inliers) < 4:
        return None
    delta = first_inliers @ linear.T + shift - second[support]
    return dict(points=points, line=line @ linear.T + shift, scale=scale, rotation_deg=rotation,
                rms=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                match_count=len(first), inlier_count=len(first_inliers),
                inlier_ratio=len(first_inliers) / len(first),
                inlier_x_span_px=float(np.ptp(first_inliers[:, 0])))


def reliable(candidate):
    return (candidate['inlier_count'] >= 12 and candidate['inlier_ratio'] >= 0.25
            and candidate['inlier_x_span_px'] >= 550 and candidate['rms'] <= 2.5)
