"""Objective functions J(q, mesh). Each must be a smooth JAX function so it can be differentiated."""

import jax.numpy as jnp

from .gas import P, U
from .mesh import Mesh


def column_mean(field, mesh: Mesh, i):
    """Volume-weighted mean of a cell field over axial column i (≈ cross-section average)."""
    return jnp.sum(field[i] * mesh.volume[i]) / jnp.sum(mesh.volume[i])


def inlet_pressure_drop(q, mesh: Mesh, outlet_p=0.0):
    """Δp = (mean gauge pressure of the first cell column) - (outlet gauge pressure)."""
    return column_mean(q[..., P], mesh, 0) - outlet_p


def bulk_velocity(q, mesh: Mesh, i):
    """Cross-section mean axial velocity at column i: ū = ∫ u 2πr dr / (π R^2) ≈ 2 Σ_j u_j V_j / (Δz R^2)."""
    dz = mesh.node[i + 1, 0, 0] - mesh.node[i, 0, 0]
    R_wall = mesh.node[i, -1, 1]
    return 2.0 * jnp.sum(q[i, :, U] * mesh.volume[i]) / (dz * R_wall ** 2)
