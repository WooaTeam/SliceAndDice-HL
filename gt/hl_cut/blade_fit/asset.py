"""Shared metric geometry for overlay scoring, replay and OBJ export."""

from display import prism, BLADE, HANDLE, mesh
from model import blade, handle
import numpy as np

# Match the floor and contact model (model.closest) in millimetres.
B_HALF = 1.0
H_HALF = 5.0


def tool_asset():
    blade_part = prism(blade, -B_HALF, B_HALF, BLADE)
    shaft = prism(handle, -H_HALF, H_HALF, HANDLE)
    return mesh(
        np.vstack([blade_part.local, shaft.local]),
        np.vstack([blade_part.faces, shaft.faces + len(blade_part.local)]),
        np.r_[blade_part.material, shaft.material],
    )
