"""Steady solver: Newton's method with pseudo-transient continuation (PTC).

Each iteration solves

    (D / CFL + J) Δq = -R(q),        D = blockdiag(λ_c M_c),

where J = dR/dq is the exact Jacobian, M_c = dU/dq converts primitive to conservative
changes in cell c, and λ_c is that cell's spectral radius (so V/Δτ_c = λ_c / CFL). The
CFL number grows by "switched evolution relaxation", CFL_k = CFL_0 ||R_0|| / ||R_k||, so the
iteration starts as robust implicit pseudo-time stepping and ends as pure Newton
(quadratic convergence).

The returned LU factorization is of the exact J at the converged state. The adjoint solve reuses it.
"""

from typing import Callable, NamedTuple

import jax
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .gas import N_VAR, P, T, FlowParams, conservative_jacobian
from .jacobian import Coloring, make_jacobian_fn, to_sparse


class SteadyResult(NamedTuple):
    q: np.ndarray
    lu: object               # scipy SuperLU of the exact Jacobian at q
    history: list            # ||R||_2 at every iteration
    converged: bool


def block_diagonal(blocks):
    """Sparse block-diagonal matrix from blocks of shape (n_cells, 4, 4)."""
    n = blocks.shape[0]
    base = np.arange(n)[:, None, None] * N_VAR
    a = np.arange(N_VAR)
    rows = np.broadcast_to(base + a[None, :, None], blocks.shape).ravel()
    cols = np.broadcast_to(base + a[None, None, :], blocks.shape).ravel()
    return sp.csc_matrix((np.asarray(blocks).ravel(), (rows, cols)), shape=(n * N_VAR, n * N_VAR))


def limit_step(q, dq, p_offset, max_relative_change=0.3):
    """Scale the update so that T and the absolute pressure never change by more than 30%."""
    ratio = max(np.max(np.abs(dq[..., T]) / q[..., T]),
                np.max(np.abs(dq[..., P]) / np.abs(q[..., P] + p_offset)))
    return min(1.0, max_relative_change / max(ratio, 1e-300))


def solve_steady(residual_of_q: Callable, q0, coloring: Coloring, spectral_radius_of_q: Callable,
                 flow: FlowParams, cfl0=1e4, cfl_max=1e12, rtol=1e-11, atol=1e-15,
                 max_iter=200, verbose=False):
    """Drive R(q) = 0 from the initial guess q0 with PTC-Newton.

    Arguments
    ---------
    residual_of_q        : q -> R(q) (mesh, BCs and parameters already bound in)
    spectral_radius_of_q : q -> λ per cell (see residual.spectral_radius)
    """
    res_fn = jax.jit(residual_of_q)
    jac_fn = make_jacobian_fn(residual_of_q, coloring)
    lam_fn = jax.jit(spectral_radius_of_q)
    M_fn = jax.jit(lambda q: conservative_jacobian(q, flow))

    q = np.asarray(q0, dtype=np.float64)
    history, cfl = [], cfl0
    for it in range(max_iter):
        R = np.asarray(res_fn(q))
        norm = float(np.linalg.norm(R))
        history.append(norm)
        if verbose:
            print(f"  iter {it:3d}  ||R|| = {norm:.3e}  CFL = {cfl:.2e}")
        if norm <= max(rtol * history[0], atol):
            break
        if it > 0:
            cfl = min(cfl_max, cfl * history[-2] / norm)

        J = to_sparse(jac_fn(q), coloring)
        lam = np.asarray(lam_fn(q)).reshape(-1)
        M = np.asarray(M_fn(q)).reshape(-1, N_VAR, N_VAR)
        A = J + block_diagonal(lam[:, None, None] / cfl * M)
        dq = spla.splu(A).solve(-R.ravel()).reshape(q.shape)
        q = q + limit_step(q, dq, flow.p_offset) * dq

    converged = history[-1] <= max(rtol * history[0], atol)
    lu = spla.splu(to_sparse(jac_fn(q), coloring))
    return SteadyResult(q, lu, history, converged)
