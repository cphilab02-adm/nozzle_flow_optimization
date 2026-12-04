"""MUSCL reconstruction of face states along one grid direction.

Input is a cell array padded with two ghost layers on each side along `axis`:
padded index k holds cell k - 2, so cells live at padded 2 .. N+1. Face f (f = 0..N)
sits between cells f-1 and f, i.e. between padded f+1 and f+2.

Left state  (from cell f-1):  q_L = q_{f-1} + 1/2 * slope(Δ_minus, Δ_plus)
Right state (from cell f):    q_R = q_f     - 1/2 * slope(Δ_plus', Δ_minus')

Two slope choices, both smooth so that Newton and the adjoint behave:
* "kappa"       : the unlimited κ = 1/3 scheme, slope = (Δ_minus + 2 Δ_plus) / 3 (3rd-order upwind-biased in 1D).
* "van_albada"  : van Albada's smooth limiter,
                  slope = (Δ_minus (Δ_plus^2 + ε) + Δ_plus (Δ_minus^2 + ε)) / (Δ_minus^2 + Δ_plus^2 + 2ε).
Slopes use index differences, so they are 2nd-order accurate on smoothly stretched grids.
"""

import jax.numpy as jnp


def slope_kappa(d_upwind, d_downwind):
    """Unlimited κ = 1/3 slope (d_upwind is the difference on the far side of the face)."""
    return (d_upwind + 2.0 * d_downwind) / 3.0


def slope_van_albada(a, b, eps=1e-12):
    """van Albada limited slope; ε keeps it smooth where a ≈ b ≈ 0."""
    return (a * (b * b + eps) + b * (a * a + eps)) / (a * a + b * b + 2.0 * eps)


def muscl_faces(Q, axis, scheme="kappa"):
    """Left/right face states from a padded array Q (two ghost layers along `axis`).

    Returns (q_L, q_R), each with N+1 entries along `axis`.
    """
    n_faces = Q.shape[axis] - 3

    def take(start):
        return jnp.take(Q, jnp.arange(start, start + n_faces), axis=axis)

    q_m1, q_0, q_1, q_2 = take(0), take(1), take(2), take(3)   # cells f-2, f-1, f, f+1
    if scheme == "kappa":
        q_L = q_0 + 0.5 * slope_kappa(q_0 - q_m1, q_1 - q_0)
        q_R = q_1 - 0.5 * slope_kappa(q_2 - q_1, q_1 - q_0)
    elif scheme == "van_albada":
        q_L = q_0 + 0.5 * slope_van_albada(q_0 - q_m1, q_1 - q_0)
        q_R = q_1 - 0.5 * slope_van_albada(q_2 - q_1, q_1 - q_0)
    else:
        raise ValueError(f"unknown reconstruction scheme {scheme!r}")
    return q_L, q_R
