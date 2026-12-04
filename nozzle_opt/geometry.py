"""Wall shapes R_w(z) for axisymmetric ducts.

Conventions used throughout the code
------------------------------------
* z is the axial coordinate, r the radial coordinate, both in metres.
* Flow enters at z = 0 and leaves at the largest z.
  (The paper draws the nozzle the other way up, with the exit at y = 0.)
* A wall shape is a plain function z -> R_w(z). Its parameters are ordinary
  arguments, so `jax.grad` can differentiate the mesh, and later the flow
  solution, with respect to them.
"""

from typing import NamedTuple

import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Wall shapes
# ---------------------------------------------------------------------------

def pipe_wall(z, radius):
    """Straight pipe: R_w(z) = radius."""
    return radius * jnp.ones_like(z)


def cone_nozzle_wall(z, R_n, L_in, L_n, half_angle):
    """Straight-cone converging section followed by a straight throat.

    This is the "straight" member of the paper's family (Li et al. 2025, Fig. 1):

        R_in = R_n + L_in * tan(theta)                      (inlet radius)
        R_w(z) = R_in - (R_in - R_n) * z / L_in    for 0 <= z <= L_in
        R_w(z) = R_n                               for L_in < z <= L_in + L_n

    Arguments
    ---------
    R_n        : throat (nozzle) radius
    L_in       : length of the converging section
    L_n        : length of the straight throat section
    half_angle : cone half-angle theta in radians (the paper quotes 2*theta)
    """
    R_in = R_n + L_in * jnp.tan(half_angle)
    converging = R_in - (R_in - R_n) * z / L_in
    return jnp.where(z < L_in, converging, R_n * jnp.ones_like(z))


class ConeNozzle(NamedTuple):
    """Parameters of a straight-cone nozzle (all lengths in metres)."""
    R_n: float          # throat radius
    L_in: float         # converging-section length
    L_n: float          # throat length
    half_angle: float   # theta, radians

    @property
    def length(self):
        return self.L_in + self.L_n

    @property
    def R_in(self):
        return self.R_n + self.L_in * jnp.tan(self.half_angle)


# Nozzles from the paper (Table 2, "Simulation" column). Table 2 gives 2*theta,
# so the half-angle is half of it. Note: the paper does not say whether these
# cases use straight or curved converging walls (that rule is in the Supporting
# Information), so here they are straight-cone approximations.
PAPER_CASE_10 = ConeNozzle(R_n=0.1778e-3, L_in=5e-3, L_n=2e-3, half_angle=jnp.pi / 9)   # 2θ = 2π/9, "long inlet"
PAPER_CASE_34 = ConeNozzle(R_n=0.1778e-3, L_in=1e-3, L_n=2e-3, half_angle=jnp.pi / 6)   # 2θ = 3π/9, "short inlet"


# ---------------------------------------------------------------------------
# Axial node distributions
# ---------------------------------------------------------------------------

def geometric_nodes(z0, z1, n_cells, size_ratio=1.0):
    """Node positions z0 = z_0 < z_1 < ... < z_n = z1 with geometrically growing cells.

    Cell widths are h_k = h_0 * g**k, k = 0..n-1, where g = size_ratio**(1/(n-1)).
    So size_ratio = (last cell width) / (first cell width); 1.0 gives uniform cells.
    """
    g = size_ratio ** (1.0 / max(n_cells - 1, 1))
    widths = g ** jnp.arange(n_cells)
    widths = widths / jnp.sum(widths)
    return z0 + (z1 - z0) * jnp.concatenate([jnp.zeros(1), jnp.cumsum(widths)])


def nozzle_axial_nodes(nozzle: ConeNozzle, n_converging, n_throat, size_ratio=0.2):
    """Axial nodes for a cone nozzle, with one node exactly at the throat corner z = L_in.

    The converging section has `n_converging` cells that shrink toward the throat
    (size_ratio = width of the last cell / width of the first cell). The throat
    has `n_throat` uniform cells.
    """
    z_conv = geometric_nodes(0.0, nozzle.L_in, n_converging, size_ratio)
    z_throat = geometric_nodes(nozzle.L_in, nozzle.length, n_throat)
    return jnp.concatenate([z_conv, z_throat[1:]])
