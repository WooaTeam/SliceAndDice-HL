"""Knife rigid coordinates in millimetres. +f goes from cutting heel to tip,
+u is blade-to-spine, +n=f cross u. Angles in degrees, up toward the spine.
The center parameter is always the midpoint of tip and heel."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import PchipInterpolator
from peektool import *


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1.0e-9)


LENGTH = 88.5
HANDLE = 115.0
BUTT_U = 26.0
HEEL_U = 10.7
# Positions in the heel-centered frame, f,u,n. Slight curvature of the blade
# edge and the diagonal junction are visible in top-down rectification.
blade = np.array(
    [
        [0.0, 0],
        [22, -1.3],
        [52, -1.4],
        [75, -0.9],
        [86, -0.3],
        [LENGTH, 0],
        [86, 5],
        [81, 9.5],
        [75, 12.4],
        [58, 14.8],
        [27, 18.8],
        [4, 21.8],
        [0, 21.2],
    ]
)
handle = np.array(
    [
        [-2, -0.4],
        [2, 21.4],
        [-4, 23.3],
        [-46, 28.6],
        [-108, 37.5],
        [-117, 37.7],
        [-120, 32.2],
        [-114, 16.8],
        [-110, 14.4],
        [-15, 1.9],
        [-9, 0.7],
    ]
)
profile = np.vstack([[LENGTH, 0.0], [0.0, 0.0], [-HANDLE, BUTT_U], [0, HEEL_U], [-48, 17.6]])


def vectors(par):
    a = np.radians(np.asarray(par)[..., 3:])
    yaw, slope, twist = np.moveaxis(a, -1, 0)
    x = -np.sin(yaw)
    y = np.cos(yaw)
    v = np.sin(slope)
    c = np.cos(slope)
    f = np.stack([x * c, y * c, v], axis=-1)
    w = np.stack([-x * v, -y * v, c], axis=-1)
    l = np.stack([y, -x, np.zeros_like(y)], axis=-1)
    u = w * np.cos(twist)[..., None] + l * np.sin(twist)[..., None]
    return f, u


def angular(f, u):
    f = unit(np.asarray(f))
    u = unit(np.asarray(u) - f * np.sum(f * u, axis=-1, keepdims=True))
    yaw = np.arctan2(-f[..., 0], f[..., 1])
    elev = np.arcsin(np.clip(f[..., 2], -1, 1))
    side = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
    twist = np.arctan2(np.sum(u * side, axis=-1), np.sum(u * np.cross(side, f), axis=-1))
    return np.degrees(np.stack([yaw, elev, twist], axis=-1))


def matrix(par):
    f, u = vectors(par)
    return np.stack([f, u, np.cross(f, u)], axis=-1)


def endpoints(par):
    v = apply(par, profile)
    return tuple(np.moveaxis(v, -2, 0))


def apply(par, P):
    f, u = vectors(par)
    p = np.asarray(P)
    w = (
        np.asarray(par)[..., :3, None].swapaxes(-1, -2)
        + (p[:, 0, None] - LENGTH * 0.5) * f[..., None, :]
        + p[:, 1, None] * u[..., None, :]
    )
    if p.shape[1] == 3:
        w += p[:, 2, None] * np.cross(f, u)[..., None, :]
    return w


def local(points, par):
    return (points - np.asarray(par)[..., :3][..., None, :]) @ matrix(par) + [LENGTH * 0.5, 0, 0]


def compact(T, H, U):
    return np.r_[0.5 * (np.asarray(T) + H), angular(np.asarray(T) - H, np.asarray(U))]


def arc(rows, ks):
    vals = np.array(rows, dtype="d")
    K = vals[:, 0]
    ks = np.clip(np.asarray(ks), K.min(), K.max())
    out = np.empty((len(ks), 6))
    out[:, :3] = PchipInterpolator(K, vals[:, 1:4], axis=0)(ks)
    pose = Slerp(K, Rotation.from_matrix(matrix(vals[:, 1:])))(ks).as_matrix()
    out[:, 3:] = angular(pose[:, :, 0], pose[:, :, 1])
    return out


def sample(poly, interval, depth=0, close=True):
    P = np.r_[poly, poly[:1]] if close else poly
    v = np.vstack(
        [
            a
            + (b - a)
            * np.linspace(0.0, 1.0, max(1, int(np.ceil(norm(b - a) / interval))), endpoint=False)[
                :, None
            ]
            for a, b in zip(P, P[1:])
        ]
    )
    return np.c_[v, np.full(len(v), depth)]


def closest(par):
    a = apply(par, blade)[..., 2].min(-1)
    b = apply(par, handle)[..., 2].min(-1)
    f, u = vectors(par)
    z = np.abs(np.cross(f, u)[..., 2])
    return np.minimum(a - z * 1.0, b - z * 5.0)


def orient_image(s, c, k, par):
    tip, heel, butt, neck, _ = endpoints(par)
    return C.project(s, c, k, np.stack([tip, heel, butt, neck], axis=0))


def draw(im, s, c, k, par, col=(115, 245, 45), line=1):
    p = C.project(s, c, k, apply(par, np.vstack([blade, handle])))
    p = np.rint(p * 16).astype("i")
    cv.polylines(im, [p[: len(blade)]], True, col, line, cv.LINE_AA, 4)
    cv.polylines(im, [p[len(blade) :]], True, (240, 155, 45), line, cv.LINE_AA, 4)
    for j, v in enumerate(orient_image(s, c, k, par)[:3]):
        cv.circle(
            im,
            tuple(np.rint(v * 16).astype(int)),
            int(1.45 * 16),
            [(255, 20, 240), (30, 20, 255), (255, 130, 20)][j],
            -1,
            cv.LINE_AA,
            4,
        )
    return im


def piece(s, c, k, par, width=260, height=160, span=324, xyz=None, other=False):
    im = img(s, c, k)
    if par is not None:
        draw(im, s, c, k, par)
    if xyz is None:
        if par is None:
            xyz = (20, -25, 38)
        else:
            tip, heel, butt, *_ = endpoints(par)
            xyz = 0.61 * tip + 0.39 * butt
    return crop(s, c, k, width, height, span, xyz, im)
