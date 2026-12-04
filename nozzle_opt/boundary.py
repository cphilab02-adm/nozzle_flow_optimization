"""Boundary conditions through ghost cells (two layers on each side).

Domain edges:  i = 0 side -> inlet,   i = N_z side -> outlet,
               j = 0 side -> axis,    j = N_r side -> wall.

A prescribed value b at a face is imposed by mirroring about it, ghost_k = 2 b - interior_k,
so the face average equals b. An extrapolated variable copies the nearest interior cell.

* Inlet  (subsonic): u, v, T prescribed; p' extrapolated.
* Outlet (subsonic): p' prescribed; u, v, T extrapolated.
* Axis:              mirror; p', u, T even, v odd.
* Wall:              no-slip (u, v odd about the wall) and adiabatic (p', T even).
"""

from typing import NamedTuple

import jax.numpy as jnp

from .gas import P, U, V, T
from .mesh import Mesh


class BoundaryData(NamedTuple):
    inlet_u: jnp.ndarray    # (N_r,) axial velocity on the inlet faces
    inlet_v: jnp.ndarray    # (N_r,) radial velocity on the inlet faces
    inlet_T: jnp.ndarray    # (N_r,) temperature on the inlet faces
    outlet_p: float         # gauge pressure p' at the outlet


def _set(q, var, value):
    return q.at[..., var].set(value)


def pad_axial(q, bc: BoundaryData):
    """Pad q (N_z, N_r, 4) with two inlet and two outlet ghost layers -> (N_z+4, N_r, 4)."""
    def inlet_ghost(interior):
        g = interior                                    # p' extrapolated (copied below)
        g = _set(g, U, 2.0 * bc.inlet_u - interior[..., U])
        g = _set(g, V, 2.0 * bc.inlet_v - interior[..., V])
        g = _set(g, T, 2.0 * bc.inlet_T - interior[..., T])
        return _set(g, P, q[0, :, P])

    def outlet_ghost(interior):
        g = q[-1]                                       # u, v, T extrapolated
        return _set(g, P, 2.0 * bc.outlet_p - interior[..., P])

    in1, in2 = inlet_ghost(q[0]), inlet_ghost(q[1])
    out1, out2 = outlet_ghost(q[-1]), outlet_ghost(q[-2])
    return jnp.concatenate([in2[None], in1[None], q, out1[None], out2[None]], axis=0)


def pad_radial(q):
    """Pad q (N_z, N_r, 4) with two axis and two wall ghost layers -> (N_z, N_r+4, 4)."""
    def axis_ghost(interior):
        return _set(interior, V, -interior[..., V])

    def wall_ghost(interior):
        g = _set(interior, U, -interior[..., U])
        return _set(g, V, -interior[..., V])

    ax1, ax2 = axis_ghost(q[:, 0]), axis_ghost(q[:, 1])
    w1, w2 = wall_ghost(q[:, -1]), wall_ghost(q[:, -2])
    return jnp.concatenate([ax2[:, None], ax1[:, None], q, w1[:, None], w2[:, None]], axis=1)


def padded_centers_axial(mesh: Mesh):
    """Cell centres with one ghost layer at inlet/outlet, mirrored through the boundary face midpoints."""
    c, f = mesh.cell_center, mesh.face_center_i
    return jnp.concatenate([(2 * f[0] - c[0])[None], c, (2 * f[-1] - c[-1])[None]], axis=0)


def padded_centers_radial(mesh: Mesh):
    """Cell centres with one ghost layer at axis/wall, mirrored through the boundary face midpoints."""
    c, f = mesh.cell_center, mesh.face_center_j
    return jnp.concatenate([(2 * f[:, 0] - c[:, 0])[:, None], c,
                            (2 * f[:, -1] - c[:, -1])[:, None]], axis=1)
