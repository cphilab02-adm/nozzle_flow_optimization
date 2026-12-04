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


def make_steady_solver(residual: Callable, spectral_radius: Callable, coloring: Coloring,
                       flow: FlowParams, cfl0=1e4, cfl_max=1e12, rtol=1e-11, atol=1e-15, max_iter=200):
    """Build solve(q0, *args, verbose=False) -> SteadyResult that drives R(q, *args) = 0 with PTC-Newton.

    residual        : (q, *args) -> R
    spectral_radius : (q, *args) -> λ per cell (see residual.spectral_radius)

    The extra arguments (e.g. shape parameters α) are passed at run time and traced, so every
    function is compiled once and reused for every new design in an optimization loop.
    """
    res_fn = jax.jit(residual)
    jac_fn = make_jacobian_fn(residual, coloring)
    lam_fn = jax.jit(spectral_radius)
    M_fn = jax.jit(lambda q: conservative_jacobian(q, flow))
    # Convergence is measured against the largest starting residual this solver has seen
    # (normally the first, cold-started solve). A warm start from a nearby solution then
    # needs to reach the same absolute level, not 1e-11 of its already-small residual.
    scale = {"ref": 0.0}

    def tolerance(history):
        return max(rtol * max(history[0], scale["ref"]), atol)

    def solve(q0, *args, verbose=False, cfl_start=None):
        """cfl_start overrides cfl0 (e.g. a large value when warm-starting from a nearby solution)."""
        q = np.asarray(q0, dtype=np.float64)
        history, cfl = [], (cfl0 if cfl_start is None else cfl_start)
        for it in range(max_iter):
            R = np.asarray(res_fn(q, *args))
            norm = float(np.linalg.norm(R))
            history.append(norm)
            if verbose:
                print(f"  iter {it:3d}  ||R|| = {norm:.3e}  CFL = {cfl:.2e}")
            if norm <= tolerance(history):
                break
            if it > 0:
                cfl = min(cfl_max, cfl * history[-2] / norm)

            J = to_sparse(jac_fn(q, *args), coloring)
            lam = np.asarray(lam_fn(q, *args)).reshape(-1)
            M = np.asarray(M_fn(q)).reshape(-1, N_VAR, N_VAR)
            A = J + block_diagonal(lam[:, None, None] / cfl * M)
            dq = spla.splu(A).solve(-R.ravel()).reshape(q.shape)
            q = q + limit_step(q, dq, flow.p_offset) * dq

        converged = history[-1] <= tolerance(history)
        scale["ref"] = max(scale["ref"], history[0])
        lu = spla.splu(to_sparse(jac_fn(q, *args), coloring))
        return SteadyResult(q, lu, history, converged)

    return solve


def solve_steady(residual_of_q: Callable, q0, coloring: Coloring, spectral_radius_of_q: Callable,
                 flow: FlowParams, verbose=False, **options):
    """One-off solve with everything already bound into residual_of_q(q) (recompiles every call).

    For repeated solves (optimization), use `make_steady_solver` instead.
    """
    solve = make_steady_solver(lambda q: residual_of_q(q), lambda q: spectral_radius_of_q(q),
                               coloring, flow, **options)
    return solve(q0, verbose=verbose)


def continuation(solve, q0, values, cfl_retries=(2e3, 2e2, 50.0), verbose=False):
    """Solve a sequence of problems solve(q, value), warm-starting each from the previous solution.

    Typical use: ramp the mass flow from a slow, easy flow up to the operating point. Warm
    starts first try a large starting CFL (fast, nearly pure Newton) and fall back to smaller
    ones if that fails. Returns a list of (value, SteadyResult).
    """
    results, q = [], q0
    for k, value in enumerate(values):
        for cfl_start in ((None,) if k == 0 else cfl_retries):
            out = solve(q, value, cfl_start=cfl_start)
            if out.converged:
                break
        if not out.converged:
            raise RuntimeError(f"continuation failed at value {value}")
        if verbose:
            print(f"  continuation value {value:.4g}: {len(out.history) - 1} Newton iterations")
        results.append((value, out))
        q = out.q
    return results
