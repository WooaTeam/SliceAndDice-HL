"""Metric parent geometry shared by slice proposals and blade triangulation."""

from dataclasses import dataclass

import numpy as np


# Dimensionless transition in the ratio of axial span to local section size.
ASPECT_SCALE = 1.6


@dataclass
class Section:
    center: np.ndarray
    width: float
    height: float
    top: float
    bottom: float
    aspect: float


class Parent:
    def __init__(self, packet):
        vertices = np.asarray(packet["vertices"], dtype=float)
        self.faces = packet.get("faces")
        # A volume centroid commutes with horizontal changes of coordinates.
        # Use mid-height vertically to retain a consistent contact-height datum.
        self.center = vertices.mean(axis=0)
        if self.faces is not None:
            a, b, c = (vertices - self.center)[self.faces].transpose(1, 0, 2)
            volumes = np.einsum("ij,ij->i", a, np.cross(b, c))
            if abs(volumes.sum()) > 1e-9:
                self.center += volumes @ (a + b + c) / (4 * volumes.sum())
        self.center[2] = 0.5 * (vertices[:, 2].min() + vertices[:, 2].max())
        self.v = vertices - self.center
        self.radius = max(40.0, np.linalg.norm(self.v, axis=1).max())
        if self.faces is not None:
            self.i = self.faces.ravel()
            self.j = self.faces[:, [1, 2, 0]].ravel()

    def contains(self, n, d, tolerance=0.0):
        span = self.v @ n
        return span.min() - tolerance < d < span.max() + tolerance

    def section(self, n, d, up):
        """Cut the *pre-event* mesh with a candidate, in the final parent frame."""
        h = self.v @ n - d
        if h.min() >= 0 or h.max() <= 0:
            return None
        if self.faces is not None:
            # One upward crossing per edge of a closed oriented mesh.
            crossing = (h[self.i] < 0) & (h[self.j] >= 0)
            i, j = self.i[crossing], self.j[crossing]
            if not len(i):
                return None
            pts = self.v[i] + (self.v[j] - self.v[i]) * (h[i] / (h[i] - h[j]))[:, None]
        else:
            pts = self.v
        side = np.cross(up, n)
        if np.linalg.norm(side) < 1e-9:
            side = np.cross([1.0, 0.0, 0.0], n)
        side /= max(np.linalg.norm(side), 1e-9)
        vertical = np.cross(n, side)
        x, z = pts @ side, pts @ vertical
        center = d * n + 0.5 * ((x.min() + x.max()) * side + (z.min() + z.max()) * vertical)
        width, height = np.ptp(x), np.ptp(z)
        levels = pts @ up
        aspect = np.ptp(h) / max(1.0, np.sqrt(width * height))
        return Section(center, width, height, levels.max(), levels.min(), aspect)

    def portion(self, n, d):
        """Soft compact-body portion prior. Either end may be the one being cut."""
        h = self.v @ n
        span, mid = np.ptp(h), (h.min() + h.max()) / 2
        lateral = np.array([-n[1], n[0], 0.0])
        lateral /= max(np.linalg.norm(lateral), 1e-9)
        diameter = max(np.ptp(self.v @ lateral), np.ptp(self.v[:, 2]))
        # Prefer the nearer end, except where an existing planar face marks the
        # opposite end as the remaining rounded surface. No handed side is fixed.
        evidence = (d - mid) / max(0.08 * span, 1.0)
        if self.faces is not None:
            a, b, c = self.v[self.faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            area = np.linalg.norm(cross, axis=1)
            alignment = np.abs(cross @ n) / np.maximum(area, 1e-9)
            position = (a + b + c) @ n / 3 - mid
            bias = area @ (alignment**12 * np.sign(position)) / max(area.sum(), 1e-9)
            evidence -= 20 * bias
        portion = min(span / 2, diameter / 3)
        return mid + np.tanh(evidence) * (span / 2 - portion), portion

    def fallback(self, packet):
        """No blade evidence. Use a central cross-section and declare the fallback."""
        values, vectors = np.linalg.eigh(self.v[:, :2].T @ self.v[:, :2])
        direction = vectors[:, -1]
        if values[1] < 2 * values[0]:
            grips = []
            for time, grip, transform in zip(packet["times"], packet["hand"], packet["motion"]):
                if time < 0 and np.isfinite(grip).all():
                    grips.append(transform[:3, :3] @ grip + transform[:3, 3] - self.center)
            if grips:
                x, y = np.median(grips, axis=0)[:2]
                if np.hypot(x, y) > 20:
                    direction = np.array([-y, x]) / np.hypot(x, y)
            elif np.isclose(values[0], values[1]):
                direction = np.array([1.0, 0.0])
        n = np.r_[direction, 0.0]
        return self.finish(np.r_[n, n @ self.center])

    def finish(self, plane):
        n = plane[:3]
        span = self.v @ n
        margin = min(2.0, 0.1 * np.ptp(span))
        d = np.clip(plane[3] - n @ self.center, span.min() + margin, span.max() - margin)
        return np.r_[n, d + n @ self.center]
