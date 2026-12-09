"""Boundary conditions through ghost cells (two layers on each side).

Domain edges:  i = 0 side -> inlet,   i = N_z side -> outlet,
               j = 0 side -> axis,    j = N_r side -> wall.

A prescribed value b at a face is imposed by mirroring about it, ghost_k = 2 b - interior_k,
so the face average equals b. An extrapolated variable is extended *linearly* from the two
nearest interior cells: ghost_k = (1 + k) q_0 - k q_1 for ghost layer k = 1, 2.

Why linear and not constant? With constant extrapolation, the MUSCL states on the two sides of
the boundary face differ by about (q_1 - q_0)/6. That spurious jump feeds the Roe dissipation
and excited an odd-even pressure mode near the inlet (≈5% of ½ρū², decaying only at 1st order).
Linear extrapolation removes the jump for linear fields. It cut that mode by about 200× (see
tests/test_pipe.py::test_no_inlet_checkerboard).

* Inlet  (subsonic): u, v, T prescribed; p' extrapolated. If `inlet_mass_flux` G = ρu is given
                     instead, the inlet velocity is u = G T_in / p_in, with p_in the linearly
                     extrapolated pressure on the inlet face (a mass-flow inlet, as in the paper).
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
    inlet_mass_flux: object = None   # (N_r,) ρu on the inlet faces; if given, overrides inlet_u


def _set(q, var, value):
    return q.at[..., var].set(value)


def inlet_velocity(q, bc: BoundaryData, p_offset):
    """Axial velocity imposed on the inlet faces: bc.inlet_u, or G T_in / p_face for a mass-flow inlet."""
    if bc.inlet_mass_flux is None:
        return bc.inlet_u
    p_face = p_offset + 1.5 * q[0, :, P] - 0.5 * q[1, :, P]      # linear extrapolation to the face
    return bc.inlet_mass_flux * bc.inlet_T / p_face


def pad_axial(q, bc: BoundaryData, p_offset=1.0):
    """Pad q (N_z, N_r, 4) with two inlet and two outlet ghost layers -> (N_z+4, N_r, 4)."""
    u_in = inlet_velocity(q, bc, p_offset)

    def inlet_ghost(k):
        interior = q[k - 1]                             # cell mirrored by ghost layer k
        g = (1 + k) * q[0] - k * q[1]                   # p' linearly extrapolated
        g = _set(g, U, 2.0 * u_in - interior[..., U])
        g = _set(g, V, 2.0 * bc.inlet_v - interior[..., V])
        return _set(g, T, 2.0 * bc.inlet_T - interior[..., T])

    def outlet_ghost(k):
        interior = q[-k]
        g = (1 + k) * q[-1] - k * q[-2]                 # u, v, T linearly extrapolated
        return _set(g, P, 2.0 * bc.outlet_p - interior[..., P])

    in1, in2 = inlet_ghost(1), inlet_ghost(2)
    out1, out2 = outlet_ghost(1), outlet_ghost(2)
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
