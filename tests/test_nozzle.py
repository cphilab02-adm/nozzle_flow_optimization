"""Phase 3 checks: the paper's Case 10 cone nozzle with a mass-flow inlet at compressible conditions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nozzle_opt  # noqa: F401
from nozzle_opt.adjoint import make_adjoint_gradient
from nozzle_opt.cases import NozzleSetup, nozzle_flow_params, nozzle_initial_state, nozzle_problem
from nozzle_opt.gas import P
from nozzle_opt.jacobian import build_coloring, make_jacobian_fn, to_sparse
from nozzle_opt.objectives import column_mean
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import continuation, make_steady_solver

COARSE = NozzleSetup(n_converging=24, n_throat=14, nr=12)
FLOW = nozzle_flow_params(COARSE)


def test_jacobian_exact_with_mass_flow_inlet():
    """The mass-flow inlet makes the ghost velocity depend on the interior pressure; the coloured
    Jacobian must still be exact."""
    mesh, bc = nozzle_problem(0.6, COARSE)
    q = nozzle_initial_state(mesh, bc)
    key = jax.random.PRNGKey(3)
    q = q + 0.01 * jax.random.normal(key, q.shape) * jnp.array([1.0, 0.1, 0.1, 1.0])
    res = lambda x: residual(x, mesh, bc, FLOW)
    coloring = build_coloring(*mesh.shape)
    J = to_sparse(make_jacobian_fn(res, coloring)(q), coloring)
    v = np.asarray(jax.random.normal(jax.random.PRNGKey(4), q.shape))
    Jv = np.asarray(jax.jvp(res, (q,), (jnp.asarray(v),))[1]).ravel()
    np.testing.assert_allclose(J @ v.ravel(), Jv, rtol=1e-10, atol=1e-12 * np.max(np.abs(Jv)))


@pytest.fixture(scope="module")
def coarse_solution():
    """Coarse Case 10 nozzle ramped to 0.7 × 1.2 slm (inlet ≈ 102 kPa, M ≈ 0.8)."""
    R_of = lambda q, f: residual(q, *nozzle_problem(f, COARSE), FLOW)
    L_of = lambda q, f: spectral_radius(q, nozzle_problem(f, COARSE)[0], FLOW)
    mesh, bc = nozzle_problem(0.05, COARSE)
    solve = make_steady_solver(R_of, L_of, build_coloring(*mesh.shape), FLOW, cfl0=50.0)
    return continuation(solve, nozzle_initial_state(mesh, bc), [0.05, 0.25, 0.45, 0.6, 0.7])[-1][1]


def test_nozzle_reaches_paper_inlet_pressure(coarse_solution):
    q = coarse_solution.q
    mesh, _ = nozzle_problem(0.7, COARSE)
    p_in_kpa = (1.0 + float(column_mean(jnp.asarray(q[..., P]), mesh, 0))) * COARSE.p_out / 1e3
    assert coarse_solution.converged
    assert p_in_kpa == pytest.approx(102.0, abs=3.0)


def test_nozzle_adjoint_matches_finite_differences(coarse_solution):
    """d(inlet pressure)/d(cone half-angle) at fixed mass flow: adjoint vs central FD."""
    F = 0.7
    theta0 = float(COARSE.nozzle.half_angle)
    R_th = lambda q, th: residual(q, *nozzle_problem(F, COARSE, th), FLOW)
    L_th = lambda q, th: spectral_radius(q, nozzle_problem(F, COARSE, th)[0], FLOW)
    mesh, _ = nozzle_problem(F, COARSE)
    solve = make_steady_solver(R_th, L_th, build_coloring(*mesh.shape), FLOW, cfl0=2e3)
    objective = lambda q, th: column_mean(q[..., P], nozzle_problem(F, COARSE, th)[0], 0)

    out = solve(coarse_solution.q, theta0)
    _, dJ = make_adjoint_gradient(objective, R_th)(jnp.asarray(out.q), theta0, out.lu)
    h = 1e-5
    Jp = float(objective(jnp.asarray(solve(out.q, theta0 + h).q), theta0 + h))
    Jm = float(objective(jnp.asarray(solve(out.q, theta0 - h).q), theta0 - h))
    assert float(dJ) == pytest.approx((Jp - Jm) / (2 * h), rel=1e-7)
