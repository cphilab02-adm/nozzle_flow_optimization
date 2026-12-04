"""Ready-made problem set-ups (mesh + boundary data as functions of shape parameters)."""

from typing import NamedTuple

import jax.numpy as jnp

from .boundary import BoundaryData
from .gas import N_VAR, P, U, T
from .geometry import geometric_nodes, pipe_wall
from .mesh import make_mesh


class PipeSetup(NamedTuple):
    """Non-dimensional laminar pipe with a parabolic (fully developed) inlet profile."""
    length: float = 6.0
    volume_flow: float = 0.01 * jnp.pi   # Q; mean velocity is Q / (π R^2)
    nz: int = 48
    nr: int = 16
    beta: float = 1.5                    # wall clustering
    T_in: float = 1.0
    outlet_p: float = 0.0                # gauge pressure at the outlet


def pipe_problem(radius, setup: PipeSetup = PipeSetup()):
    """Mesh and boundary data for a pipe of the given radius (differentiable in `radius`)."""
    z = geometric_nodes(0.0, setup.length, setup.nz)
    mesh = make_mesh(z, pipe_wall(z, radius), setup.nr, setup.beta)
    r_face = mesh.face_center_i[0, :, 1]
    mean_u = setup.volume_flow / (jnp.pi * radius ** 2)
    bc = BoundaryData(inlet_u=2.0 * mean_u * (1.0 - (r_face / radius) ** 2),
                      inlet_v=jnp.zeros(setup.nr),
                      inlet_T=setup.T_in * jnp.ones(setup.nr),
                      outlet_p=setup.outlet_p)
    return mesh, bc


def initial_state(mesh, bc: BoundaryData):
    """Uniform guess: p' = outlet value, inlet velocity profile copied downstream, v = 0, T = inlet T."""
    nz, nr = mesh.shape
    q = jnp.zeros((nz, nr, N_VAR))
    q = q.at[..., P].set(bc.outlet_p)
    q = q.at[..., U].set(jnp.broadcast_to(bc.inlet_u, (nz, nr)))
    return q.at[..., T].set(jnp.broadcast_to(bc.inlet_T, (nz, nr)))
