"""Phase 1 acceptance tests: low-Mach pipe flow, convergence order, Mach invariance, adjoint.

Set-up: non-dimensional pipe of radius 1, parabolic inlet profile, Re_D = ρ ū D / μ = 50.
At M ≈ 0.01 the compressible solution must reproduce Hagen-Poiseuille:
    u(r) = 2 ū (1 - r^2/R^2),   dp/dz = -8 μ ū / R^2.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import nozzle_opt  # noqa: F401
from nozzle_opt.adjoint import adjoint_gradient
from nozzle_opt.cases import PipeSetup, initial_state, pipe_problem
from nozzle_opt.gas import P, U, FlowParams
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.objectives import bulk_velocity, inlet_pressure_drop
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

RE_D = 50.0


def solve_pipe(nr, mean_u=0.01, radius=1.0):
    setup = PipeSetup(nz=3 * nr, nr=nr, volume_flow=mean_u * np.pi)
    flow = FlowParams(mu_ref=mean_u * 2.0 / RE_D)
    mesh, bc = pipe_problem(radius, setup)
    out = solve_steady(lambda q: residual(q, mesh, bc, flow), initial_state(mesh, bc),
                       build_coloring(*mesh.shape), lambda q: spectral_radius(q, mesh, flow), flow)
    return out, mesh, flow, setup


def poiseuille_errors(out, mesh, flow):
    """(relative L2 profile error at mid-pipe, relative error of the mean pressure gradient)."""
    q = jnp.asarray(out.q)
    i = mesh.shape[0] // 2
    ub = float(bulk_velocity(q, mesh, i))
    r = np.asarray(mesh.cell_center[i, :, 1])
    w = np.asarray(mesh.volume[i])
    profile_err = np.sqrt(np.sum((out.q[i, :, U] - 2 * ub * (1 - r ** 2)) ** 2 * w) / np.sum(w)) / ub
    z = np.asarray(mesh.cell_center[:, 0, 0])
    p_mean = np.sum(out.q[..., P] * np.asarray(mesh.volume), 1) / np.sum(np.asarray(mesh.volume), 1)
    n = len(z)
    slope = np.polyfit(z[n // 4:3 * n // 4], p_mean[n // 4:3 * n // 4], 1)[0]
    return profile_err, abs(slope / (-8 * flow.mu_ref * ub) - 1)


def test_newton_converges_quadratically():
    out, *_ = solve_pipe(12)
    assert out.converged
    assert len(out.history) <= 8
    assert out.history[-1] < 1e-11 * out.history[0]


def test_poiseuille_second_order():
    errs = [poiseuille_errors(*solve_pipe(nr)[:3]) for nr in (8, 16, 32)]
    profile = [e[0] for e in errs]
    dpdz = [e[1] for e in errs]
    assert profile[-1] < 1e-3
    assert np.log2(profile[1] / profile[2]) == pytest.approx(2.0, abs=0.2)
    assert np.log2(dpdz[1] / dpdz[2]) == pytest.approx(2.0, abs=0.3)


def test_low_mach_invariance():
    """At fixed Re the solution must not depend on Mach as M -> 0 (checks the low-Mach Roe fix)."""
    errs = [poiseuille_errors(*solve_pipe(16, mean_u)[:3])[0] for mean_u in (0.05, 0.01, 0.002)]
    assert max(errs) < 3e-3
    assert max(errs) / min(errs) < 1.25


def test_no_inlet_checkerboard():
    """The odd-even pressure mode near the inlet stays below 0.1% of ½ρū².

    With constant (zero-gradient) extrapolation at the inlet/outlet it was about 5%.
    """
    mean_u = 0.01
    out, mesh, _, _ = solve_pipe(16, mean_u)
    p = out.q[:15, :, P] / (0.5 * mean_u ** 2)
    odd_even = np.max(np.abs(p[1:-1] - 0.5 * (p[:-2] + p[2:])))
    assert odd_even < 1e-3


def test_adjoint_gradient_of_pressure_drop():
    """dΔp/dR at fixed volume flow: adjoint vs finite differences vs Hagen-Poiseuille (-4 Δp / R)."""
    nr = 12
    setup = PipeSetup(nz=3 * nr, nr=nr)
    flow = FlowParams(mu_ref=0.01 * 2.0 / RE_D)
    coloring = build_coloring(setup.nz, setup.nr)

    def R_of(q, radius):
        mesh, bc = pipe_problem(radius, setup)
        return residual(q, mesh, bc, flow)

    def objective(q, radius):
        return inlet_pressure_drop(q, pipe_problem(radius, setup)[0])

    def solve(radius):
        mesh, bc = pipe_problem(radius, setup)
        return solve_steady(lambda q: R_of(q, radius), initial_state(mesh, bc), coloring,
                            lambda q: spectral_radius(q, mesh, flow), flow)

    radius, h = 1.0, 1e-5
    out = solve(radius)
    J, dJ = adjoint_gradient(objective, R_of, jnp.asarray(out.q), radius, out.lu)
    fd = (float(objective(jnp.asarray(solve(radius + h).q), radius + h))
          - float(objective(jnp.asarray(solve(radius - h).q), radius - h))) / (2 * h)
    assert float(dJ) == pytest.approx(fd, rel=1e-7)
    assert float(dJ) == pytest.approx(-4.0 * J / radius, rel=2e-3)


def test_compressible_pipe_matches_1d_friction_flow_at_low_mach():
    """Phase 2: at inlet M = 0.1 the bulk pressure follows the 1D friction-flow model
    (parabolic-profile flux factors) to discretization level; the gap grows like M² at higher Mach."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[1] / "examples" / "03_pipe_fanno.py"
    spec = importlib.util.spec_from_file_location("fanno_example", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    devs = {}
    for M_in in (0.1, 0.3):
        mesh, out, flow = ex.solve_pipe(M_in, 12)
        _, _, M_b, _, _, dev = ex.compare(mesh, out, flow)
        devs[M_in] = (dev["profile"], M_b[-1])
    assert devs[0.1][0] < 5e-3
    assert devs[0.3][0] / devs[0.3][1] ** 2 == pytest.approx(0.45, abs=0.1)
