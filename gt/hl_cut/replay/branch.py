"""Spatial agreement between measured blade rays and a live mesh."""

import numpy as np


def affinity(packet, mesh, mat):
    """Score each live parent's spatial agreement with recent *measured* blade rays.
    Include oblique views but downweight very wide masks, near-parallel blade planes,
    and projected axes missing the object. No future track start/end enters this score.
    """
    scores = []
    weights = []
    for i, dt in enumerate(packet["times"]):
        center = mat[i, :3, 3]
        rot = mat[i, :3, :3]
        for j in np.flatnonzero(packet["scores"][i] > 0):
            rays = packet["rays"][i, j].astype(float)
            q = packet["centers"][i, j] - center
            eigen, v = np.linalg.eigh(rays.T @ rays / len(rays))
            n = v[:, 0]
            length, width = np.sqrt(np.clip(eigen[[1, 0]], 0, None)) * np.linalg.norm(q)
            miss = abs(q @ n)
            span = mesh.local @ (rot.T @ n)
            radius = max(5, span.max() if q @ n > 0 else -span.min())
            theta = np.linalg.norm(n[:2])
            center_ray = np.linalg.norm(q - (q @ v[:, 2]) * v[:, 2])
            w = (
                float(packet["scores"][i, j])
                * np.exp(dt / 0.45)
                * theta**3
                * min(length / 20, 1) ** 2
                / (1 + (width / 8) ** 2)
            )
            if w < 0.0005:
                continue
            near = np.exp(-0.5 * (max(0, miss - radius) / 10) ** 2)
            near /= 1 + (miss / (radius + 3)) ** 4
            near /= 1 + (center_ray / (0.68 * np.max(np.linalg.norm(mesh.local, axis=1)) + 33)) ** 4
            scores.append(near)
            weights.append(w)
    return float(np.average(scores, weights=weights)) if weights else 0.0
