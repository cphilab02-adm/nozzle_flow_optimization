"""Adjoint-gradient evaluation of an objective J(q, x) on the nozzle, for use with scipy optimizers.

The optimizer works in scaled variables y (all of order one):

    y[:N_SHAPE] = α_k,      y[-2] = L_in / L_in(Case 10),      y[-1] = θ / θ(Case 10)
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from .nozzle import N_SHAPE, R_N, NozzleSetup, Solver, diagnostics

L_REF = 5e-3 / R_N
THETA_REF = np.pi / 9
SCALE = np.concatenate([np.ones(N_SHAPE), [L_REF, THETA_REF]])

# ranges: α in [-2, 2], L_in in [1, 20] mm, θ in [10°, 50°]
BOUNDS = [(-2.0, 2.0)] * N_SHAPE + [(1e-3 / R_N / L_REF, 20e-3 / R_N / L_REF),
                                    (np.deg2rad(10) / THETA_REF, np.deg2rad(50) / THETA_REF)]


def to_x(y):
    return jnp.asarray(y) * SCALE


class Problem:
    """Flow solve (warm-started) + discrete adjoint for one objective J(q, x)."""

    def __init__(self, objective, solver: Solver, scale=None):
        self.solver, self.setup = solver, solver.setup
        self.scale = SCALE if scale is None else np.asarray(scale)
        self.grad_fn = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))
        res = solver.res
        self.vjp_x = jax.jit(lambda q, x, lam: jax.vjp(lambda xx: res(q, xx, 1.0), x)[1](lam)[0])
        self.q = None
        self.log = []
        self.cold_fallback = True

    def flow(self, x):
        """Converged state and LU for design x: warm start first, cold continuation as fallback."""
        if self.q is not None:
            for cfl0 in (1e6, 1e3, 50.0):
                q, lu, hist, ok = self.solver.solve(x, self.q, 1.0, cfl0=cfl0, max_iter=60)
                if ok:
                    return q, lu, len(hist) - 1
            if not self.cold_fallback:          # cheap rejection: let the line search shorten the step
                return None, None, 0
        q, lu, hist, ok = self.solver.solve_cold(x)
        return (q, lu, len(hist) - 1) if ok else (None, None, 0)

    def value_and_grad(self, y, extra=None):
        """J and dJ/dy. Returns (inf-like, 0) if the flow solve fails, so a line search backs off."""
        t0 = time.time()
        x = jnp.asarray(y) * self.scale
        q, lu, its = self.flow(x)
        if q is None:
            print("  flow solve FAILED for this design", flush=True)
            return 1e3, np.zeros(len(y))
        self.q = q
        qj = jnp.asarray(q)
        J, (dJdq, dJdx) = self.grad_fn(qj, x)
        lam = lu.solve(-np.asarray(dJdq).ravel(), trans="T").reshape(q.shape)
        g = (np.asarray(dJdx) + np.asarray(self.vjp_x(qj, x, jnp.asarray(lam)))) * self.scale
        rec = dict(y=np.array(y, dtype=float).tolist(), J=float(J), grad=g.tolist(), newton=its,
                   seconds=time.time() - t0, **diagnostics(q, x, self.setup))
        if extra is not None:
            rec.update(extra(qj, x))
        self.log.append(rec)
        return float(J), g
