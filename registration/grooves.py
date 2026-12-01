"""Estimate a module's dominant groove axis for a second registration hypothesis."""
import cv2
import numpy as np


def groove_angle(image, line):
    x0, x1 = np.sort(line[:, 0]).astype(int)
    center = int(line[:, 1].mean())
    x0 += 24
    x1 -= 24
    y0, y1 = max(0, center-68), min(image.shape[0], center+69)
    roi = image[y0:y1, max(x0, 0):x1]
    if roi.shape[1] < 300 or roi.shape[0] < 85:
        return None
    # The long ridges are shared across most of the centre patch.
    edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 18, 50)
    detected = cv2.HoughLines(edges, 1, np.pi/1440, round(roi.shape[1]*0.32),
                              min_theta=np.deg2rad(79), max_theta=np.deg2rad(101))
    if detected is None or len(detected) < 4:
        return None
    candidates = detected[:24, 0]
    angle = candidates[:, 1] - np.pi/2
    weight = 1 / np.sqrt(np.arange(1, len(angle)+1))
    consistent = np.abs(angle-np.median(angle)) <= np.deg2rad(0.4)
    if consistent.sum() < 4 or weight[consistent].sum() < 0.67*weight.sum():
        return None
    return float(np.average(angle[consistent], weights=weight[consistent]))


def rectify(source_pts, source_line, candidate, source_angle, target_image):
    if candidate is None or source_angle is None:
        return None
    target_angle = groove_angle(target_image, candidate['line'])
    if target_angle is None:
        return None
    theta = target_angle-source_angle
    if abs(np.rad2deg(theta)-candidate['rotation_deg']) > 4:
        return None
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, s], [-s, c]])
    left, right = source_pts[0], source_pts[1:].mean(0)
    target_left, target_right = candidate['points'][0], candidate['points'][1:].mean(0)
    span = ((right-left) @ rot)[0]
    if span < 400:
        return None
    scale = (target_right[0]-target_left[0])/span
    if not 0.80 <= scale <= 1.23:
        return None
    revised = (source_line-right) @ rot * scale + target_right
    return revised, float(np.rad2deg(theta)), float(scale)
