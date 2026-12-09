"""Discrete adjoint: gradient of an objective J(q, α) subject to R(q, α) = 0.

    (dR/dq)^T λ = -(dJ/dq)^T                   (one transposed solve, reusing Newton's LU)
    dJ/dα = ∂J/∂α + λ^T ∂R/∂α                  (one reverse-mode product through mesh + BCs)

The cost does not depend on how many shape parameters α holds.

Usage in an optimization loop (compiles once, then fast):

    gradient = make_adjoint_gradient(objective, residual)
    J, dJ_dalpha = gradient(q, alpha, lu)
"""

from typing import Callable

import jax
import numpy as np


def make_adjoint_gradient(objective: Callable, residual: Callable):
    """Build a compiled function (q, α, lu) -> (J, dJ/dα).

    objective : (q, α) -> scalar
    residual  : (q, α) -> R, same shape as q
    """
    partials = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))

    @jax.jit
    def lambda_dR_dalpha(q, alpha, lam):
        _, R_vjp = jax.vjp(lambda a: residual(q, a), alpha)
        return R_vjp(lam)[0]

    def gradient(q, alpha, lu):
        J, (dJ_dq, dJ_dalpha) = partials(q, alpha)
        lam = lu.solve(-np.asarray(dJ_dq).ravel(), trans="T").reshape(q.shape)
        total = jax.tree_util.tree_map(lambda a, b: a + b, dJ_dalpha, lambda_dR_dalpha(q, alpha, lam))
        return float(J), total

    return gradient


def adjoint_gradient(objective: Callable, residual: Callable, q, alpha, lu):
    """One-off convenience wrapper around `make_adjoint_gradient` (recompiles on every call)."""
    return make_adjoint_gradient(objective, residual)(q, alpha, lu)
