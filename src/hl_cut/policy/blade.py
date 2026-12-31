"""Estimate a 3D knife axis, or back-project a single view when depth is uncertain."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .shape import ASPECT_SCALE


@dataclass
class Masks:
    normals: np.ndarray
    offsets: np.ndarray
    scores: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    lengths: np.ndarray
    sights: np.ndarray


def observe(packet, t, origin):
    """The short axis of the uncentered ray moment defines a camera plane."""
    items = []
    usable = packet["usable"][t]
    if "exposure" in packet:
        usable = usable & (packet["exposure"][t] < 0)
    for camera, rays, valid, score in zip(
        packet["centers"][t], packet["rays"][t], usable, packet["scores"][t]
    ):
        if not valid or not np.isfinite(camera).all() or not score > 0:
            continue
        rays = rays[np.isfinite(rays).all(axis=1)].astype(float)
        if len(rays) < 8:
            continue
        values, vectors = np.linalg.eigh(rays.T @ rays / len(rays))
        width, length = np.sqrt(values[:2].clip(0))
        center = camera - origin
        if length * np.linalg.norm(center) < 1:
            continue
        m = vectors[:, 0]
        items.append((m, m @ center, score, center, width, length, vectors[:, 2]))
    return Masks(*map(np.asarray, zip(*items))) if items else None


def _roll(n, up, axis, rays, widths, lengths, errors, weights):
    """Fit projected cross-blade RMS widths with a robust loss and a vertical prior."""
    distance = np.linalg.norm(rays, axis=1)
    m = np.cross(axis, rays)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    # The blade is about 21 mm high. A uniform strip would have RMS 21/sqrt(12)
    # mm. Allow some taper and a segmentation blur floor in quadrature.
    angles = np.linspace(-0.45, 0.45, 91)
    vertical = np.cos(angles)[:, None] * up - np.sin(angles)[:, None] * n
    expected = np.hypot(1.3, 5.7 * (vertical @ m.T))
    residual = (widths * distance - expected) / 0.6
    support = np.sqrt(weights) * np.minimum(1, lengths * distance / 18) ** 2
    support /= 1 + (errors / 4) ** 2
    costs = np.log1p(residual**2) @ support + 0.5 * (angles / 0.32) ** 2
    mass = np.exp(-2.5 * (costs - costs.min()))
    return (mass @ angles) / mass.sum()


def project(masks, grip, parent, rotation, fit_roll):
    """One projected axis per view, using local height when the section is narrow."""
    top = np.max(parent.v @ rotation[:, 2])
    for j, m in enumerate(masks.normals):
        horizontal = np.linalg.norm(m[:2])
        if horizontal < 0.4:
            continue
        cam, sight = masks.centers[j], masks.sights[j]
        distance = np.linalg.norm(cam)
        length, width = masks.lengths[j] * distance, masks.widths[j] * distance
        miss = np.linalg.norm(cam - (cam @ sight) * sight)
        quality = float(masks.scores[j]) * horizontal**5 * min(length / 22, 1) ** 2
        quality /= (1 + (width / 6) ** 2) * (1 + (miss / (parent.radius + 20)) ** 4)
        if quality < 0.01:
            continue
        # Orient the blade from the grip toward the parent. With no grip, use
        # the viewing side as the weak pitch reference, never the sign of X.
        n0 = np.r_[m[:2] / horizontal, 0.0]
        forward = np.array([-n0[1], n0[0], 0.0])
        height = 0.85 * top
        if np.isfinite(grip).all():
            slope = np.clip((grip[2] - height) / max(50.0, np.linalg.norm(grip[:2])), -0.4, 0.4)
            slope *= -np.sign(grip @ forward)
        else:
            slope = -0.15 * np.sign(cam @ forward)
        sine = m[2] * slope / horizontal
        n = np.sqrt(1 - sine**2) * n0 - sine * forward
        d = (masks.offsets[j] - height * m[2]) / (n @ m)
        quality /= 1 + (d / parent.radius) ** 4
        if quality < 0.01 or not parent.contains(rotation @ n, d, 5.0):
            continue
        section = parent.section(rotation @ n, d, rotation[:, 2])
        stretch = 0.0 if section is None else 1 / (1 + (ASPECT_SCALE / section.aspect) ** 4)
        if section is not None and stretch > 0.01:
            # An off-center cut may meet the blade far along its length. Resolve
            # the projection at the local chord rather than the parent center.
            anchor = rotation.T @ section.center
            anchor[2] = section.top + 7.0
            point = anchor + n * ((masks.offsets[j] - m @ anchor) / (m @ n))
            axis = np.array([-n[1], n[0], -slope])
            axis /= np.linalg.norm(axis)
            up = np.cross(n, axis)
            theta = 0.0
            if fit_roll:
                theta = _roll(
                    n,
                    up,
                    axis,
                    (point - cam)[None],
                    masks.widths[j : j + 1],
                    masks.lengths[j : j + 1],
                    np.zeros(1),
                    np.ones(1),
                )
            tilted = np.cos(theta) * n + np.sin(theta) * up
            n = (1 - stretch) * n + stretch * tilted
            d = (1 - stretch) * d + stretch * (tilted @ point)
            norm = np.linalg.norm(n)
            n, d = n / norm, d / norm
        if parent.contains(rotation @ n, d, 5.0):
            yield np.r_[rotation @ n, d], quality, stretch


def estimate(masks, parent, rotation, fit_roll):
    """Find the best supported line among pairs, then recover a tilted cut plane."""
    lengths_mm = masks.lengths * np.linalg.norm(masks.centers, axis=1)
    quality = masks.scores * (1 - masks.widths / masks.lengths) * np.minimum(lengths_mm / 15, 1)
    keep = (lengths_mm >= 4) & (masks.widths < 0.85 * masks.lengths)
    if keep.sum() < 2:
        return None
    a, b, weights = masks.normals[keep], masks.offsets[keep], quality[keep]
    # Every camera plane pair defines a line. Check its fit over half a blade.
    i, j = np.array(list(combinations(range(len(a)), 2))).T
    axes = np.cross(a[i], a[j])
    separation = np.linalg.norm(axes, axis=1)
    axes /= np.maximum(separation[:, None], 1e-9)
    good = (separation > 0.15) & (np.abs(axes[:, 2]) < 0.75)
    if not np.any(good):
        return None
    i, j, axes, separation = i[good], j[good], axes[good], separation[good]
    points = np.linalg.solve(
        np.stack([a[i], a[j], axes], axis=1),
        np.column_stack([b[i], b[j], np.zeros(len(i))])[:, :, None],
    )[:, :, 0]
    errors = np.hypot(points @ a.T - b, 45 * (axes @ a.T))
    support = (1 / (1 + (errors / 6) ** 2)) @ weights
    strength = (
        support * np.sqrt(separation) / (1 + (np.linalg.norm(points, axis=1) / parent.radius) ** 2)
    )
    for k in np.argsort(-strength):
        axis, point = axes[k], points[k]
        n = np.array([axis[1], -axis[0], 0.0]) / np.linalg.norm(axis[:2])
        section = parent.section(rotation @ n, n @ point, rotation[:, 2])
        if section is None:
            continue
        # Locate the line at the center of the local chord.
        contact = rotation.T @ section.center
        along = axis[:2] @ (contact[:2] - point[:2]) / (axis[:2] @ axis[:2])
        point = point + along * axis
        clearance = point[2] - section.top
        if clearance > 35 or point[2] < section.bottom - 5:
            continue
        up = np.cross(n, axis)
        theta = 0.0
        if fit_roll:
            theta = _roll(
                n,
                up,
                axis,
                point - masks.centers[keep],
                masks.widths[keep],
                masks.lengths[keep],
                errors[k],
                weights,
            )
        normal = np.cos(theta) * n + np.sin(theta) * up
        pose = np.r_[rotation @ normal, point @ normal]
        if not parent.contains(pose[:3], pose[3]):
            continue
        quality = support[k] * np.sqrt(separation[k]) / (1 + (max(0, clearance - 10) / 15) ** 2)
        # A third corroborating view makes contact depth useful even on round bodies.
        coverage = np.sum(errors[k] < 4) >= 3
        entry = coverage * np.clip((12 - clearance) / 12, 0, 1) * min(1, separation[k] / 0.9)
        return pose, quality, entry
    return None
