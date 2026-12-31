"""First rule. Intersect image axes, then use the vertical plane through the axis."""

from itertools import combinations

import numpy as np


def _axes(packet, t, center):
    """Back-project each line to a plane in coordinates relative to center."""
    for camera, rays, usable, score in zip(
        packet["centers"][t], packet["rays"][t], packet["usable"][t], packet["scores"][t]
    ):
        if not usable or not np.isfinite(camera).all():
            continue
        rays = rays[np.isfinite(rays).all(axis=1)].astype(float)
        if len(rays) < 8:
            continue
        # Through the camera origin, so fit without subtracting the mean.
        values, vectors = np.linalg.eigh(rays.T @ rays)
        if values[1] < 1e-9:
            continue
        n = vectors[:, 0]
        quality = 1.0 - np.sqrt(max(0.0, values[0]) / values[1])
        weight = np.clip(np.nan_to_num(score), 0.1, 1.0) * quality
        yield n, n @ (camera - center), weight


def _frame(packet, t, center):
    axes = list(_axes(packet, t, center))
    if len(axes) < 2:
        return
    normals, offsets, weights = map(np.array, zip(*axes))
    best = 0.0
    result = None
    for i, j in combinations(range(len(axes)), 2):
        u = np.cross(normals[i], normals[j])
        separation = np.linalg.norm(u)
        if separation < 0.15:
            continue
        u /= separation
        if abs(u[2]) > 0.85:
            continue
        # Nearest point on the line to the parent center.
        p = np.linalg.solve(np.stack([normals[i], normals[j], u]), [offsets[i], offsets[j], 0])
        # Reprojection errors at the center and over the length of the blade.
        error2 = (normals @ p - offsets) ** 2 + (45 * (normals @ u)) ** 2
        support = weights @ (1 / (1 + error2 / 7**2))
        value = support * np.sqrt(separation) / (1 + (p @ p) / 50**2)
        if value > best:
            n = np.array([u[1], -u[0], 0.0]) / np.linalg.norm(u[:2])
            best = value
            result = n, n @ p, value
    return result


def _combine(planes, strengths, center):
    """Sign-invariant medoid and robust local average, with d relative to center."""
    if not planes:
        return np.array([1.0, 0.0, 0.0, center[0]])
    planes = np.stack(planes)
    strengths = np.array(strengths)
    scaled = planes * [25, 25, 25, 1]
    delta = scaled[:, None] - scaled[None, :]
    opposite = scaled[:, None] + scaled[None, :]
    dist2 = np.minimum((delta**2).sum(axis=2), (opposite**2).sum(axis=2))
    proximity = 1 / (1 + dist2 / 10**2)
    i = np.argmax(proximity @ strengths)
    signs = np.where(planes[:, :3] @ planes[i, :3] >= 0, 1, -1)
    plane = (strengths * proximity[i] * signs) @ planes
    plane /= np.linalg.norm(plane[:3])
    plane[3] += plane[:3] @ center
    return plane


def predict(packet):
    vertices = np.asarray(packet["vertices"], dtype=float)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    planes, strengths = [], []
    for t, time in enumerate(packet["times"]):
        if not -0.8 <= time < 0.0:
            continue
        transform = packet["motion"][t]
        rotation = transform[:3, :3]
        origin = rotation.T @ (center - transform[:3, 3])
        observation = _frame(packet, t, origin)
        if observation is None:
            continue
        normal, offset, confidence = observation
        planes.append(np.r_[rotation @ normal, offset])
        strengths.append(confidence * np.exp(time / 0.22))
    return _combine(planes, strengths, center)
