"""Conditional plane estimate with local parent geometry and silhouette roll."""

import numpy as np

from ..v0 import _combine
from .blade import estimate, observe, project
from .shape import ASPECT_SCALE, Parent


def _prior(projected, parent, compact):
    n = projected[:3].copy()
    d = projected[3] - n @ parent.center
    target, thickness = parent.portion(n, d)
    delta = target - d
    scale = np.clip(thickness / 2, 1.0, 10.0)
    step = 0.75 * compact * delta / (1 + (delta / scale) ** 2)
    n[2] += step / max(40.0, np.ptp(parent.v[:, 2]))
    return np.r_[n, d + step + n @ parent.center] / np.linalg.norm(n)


def _evidence(packet, parent, fit_roll):
    mono, weights = [], []
    lines, strength, contact = [], [], []
    total = 0.0
    for t, time in enumerate(packet["times"]):
        if time >= 0:
            continue
        recent = np.exp(time / 0.18)
        total += recent
        transform = packet["motion"][t]
        rotation = transform[:3, :3]
        origin = rotation.T @ (parent.center - transform[:3, 3])
        masks = observe(packet, t, origin)
        if masks is None:
            continue
        grip = packet["hand"][t] - origin
        for plane, quality, stretch in project(masks, grip, parent, rotation, fit_roll):
            mono.append(plane)
            weights.append(quality * np.exp(time / (1 - 0.8 * stretch)))
        frame = estimate(masks, parent, rotation, fit_roll)
        if frame is not None:
            plane, quality, entry = frame
            strength.append(quality * recent)
            lines.append(plane)
            contact.append(entry)
    projected = parent.finish(_combine(mono, weights, parent.center)) if mono else None
    fitted = _combine(lines, strength, parent.center) if lines else None
    confidence = sum(strength) / total if lines else 0.0
    entry = np.average(contact, weights=strength) * min(1.0, confidence) if lines else 0.0
    return projected, fitted, confidence, entry, len(lines)


def infer(packet, *, fit_roll=True, adaptive_fusion=True, use_portion=True):
    """Return a plane and observation diagnostics. Switches are for ablations only."""
    parent = Parent(packet)
    projected, fitted, confidence, entry, count = _evidence(packet, parent, fit_roll)
    diag = dict(stereo_frames=count, fallback=False, aspect=None, stereo_weight=0.0)
    if fitted is None and projected is None:
        diag["fallback"] = True
        return parent.fallback(packet), diag
    if projected is None:
        diag["stereo_weight"] = 1.0
        return parent.finish(fitted), diag

    def aspect(plane):
        section = parent.section(
            plane[:3], plane[3] - parent.center @ plane[:3], np.array([0.0, 0.0, 1.0])
        )
        return 1.0 if section is None else section.aspect

    ratio = aspect(projected)
    if fitted is not None:
        ratio = (ratio + confidence * aspect(fitted)) / (1 + confidence)
    diag["aspect"] = float(ratio)
    # A narrow local section makes the global portion prior less informative.
    # Shift weight to triangulation smoothly, subject to recent supporting views.
    elongated = (ratio / ASPECT_SCALE) ** 4
    if use_portion:
        projected = _prior(projected, parent, 1 / (1 + elongated))
    if fitted is None:
        return parent.finish(projected), diag
    odds = confidence * elongated if adaptive_fusion else confidence
    weight = 1 - (1 - entry) / (1 + odds)
    diag["stereo_weight"] = float(weight)
    if fitted[:3] @ projected[:3] < 0:
        projected = -projected
    plane = weight * fitted + (1 - weight) * projected
    return parent.finish(plane / np.linalg.norm(plane[:3])), diag


def predict(packet):
    """Return the unit world normal and offset in mm, n @ X = d."""
    return infer(packet)[0]
