"""Discrete adjoint: gradient of an objective J(q, α) subject to R(q, α) = 0.

    (dR/dq)^T λ = -(dJ/dq)^T                   (one transposed solve, reusing Newton's LU)
    dJ/dα = ∂J/∂α + λ^T ∂R/∂α                  (one reverse-mode product through mesh + BCs)

The cost does not depend on how many shape parameters α holds.
"""

from typing import Callable

import jax
import numpy as np


def adjoint_gradient(objective: Callable, residual: Callable, q, alpha, lu):
    """Return (J, dJ/dα).

    objective : (q, α) -> scalar
    residual  : (q, α) -> R, same shape as q
    q         : converged state for parameters α
    lu        : scipy SuperLU factorization of dR/dq at q (from solver.solve_steady)
    """
    J, (dJ_dq, dJ_dalpha) = jax.value_and_grad(objective, argnums=(0, 1))(q, alpha)
    lam = lu.solve(-np.asarray(dJ_dq).ravel(), trans="T").reshape(q.shape)
    _, R_vjp = jax.vjp(lambda a: residual(q, a), alpha)
    (lam_dR_dalpha,) = R_vjp(lam)
    total = jax.tree_util.tree_map(lambda a, b: a + b, dJ_dalpha, lam_dR_dalpha)
    return float(J), total
