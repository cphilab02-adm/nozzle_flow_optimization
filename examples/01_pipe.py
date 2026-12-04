"""Phase 1 demo: low-Mach laminar pipe flow, compared with Hagen-Poiseuille, plus an adjoint gradient.

Non-dimensional pipe: radius 1, length 6, Re_D = 50, mean velocity 0.01 (M ≈ 0.008).

Run:  python examples/01_pipe.py      ->  examples/output/pipe.png
"""

import time
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import nozzle_opt  # noqa: F401
from nozzle_opt.adjoint import adjoint_gradient
from nozzle_opt.cases import PipeSetup, initial_state, pipe_problem
from nozzle_opt.gas import P, U, FlowParams
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.objectives import bulk_velocity, inlet_pressure_drop
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

SETUP = PipeSetup(nz=48, nr=16)
FLOW = FlowParams(mu_ref=0.01 * 2.0 / 50.0)     # Re_D = 50
COLORING = build_coloring(SETUP.nz, SETUP.nr)


def residual_of(q, radius):
    mesh, bc = pipe_problem(radius, SETUP)
    return residual(q, mesh, bc, FLOW)


def objective(q, radius):
    return inlet_pressure_drop(q, pipe_problem(radius, SETUP)[0])


def solve(radius, verbose=False):
    mesh, bc = pipe_problem(radius, SETUP)
    return solve_steady(lambda q: residual_of(q, radius), initial_state(mesh, bc), COLORING,
                        lambda q: spectral_radius(q, mesh, FLOW), FLOW, verbose=verbose)


def main():
    radius = 1.0
    mesh, _ = pipe_problem(radius, SETUP)

    t0 = time.time()
    out = solve(radius, verbose=True)
    t1 = time.time()
    J, dJ = adjoint_gradient(objective, residual_of, jnp.asarray(out.q), radius, out.lu)
    t2 = time.time()
    h = 1e-5
    fd = (float(objective(jnp.asarray(solve(radius + h).q), radius + h))
          - float(objective(jnp.asarray(solve(radius - h).q), radius - h))) / (2 * h)
    print(f"\nsolve {t1 - t0:.2f}s, adjoint {t2 - t1:.2f}s")
    print(f"Δp                   = {J:.8e}")
    print(f"dΔp/dR  adjoint      = {float(dJ):.10e}")
    print(f"dΔp/dR  central FD   = {fd:.10e}   (rel. diff {abs(float(dJ) / fd - 1):.1e})")
    print(f"dΔp/dR  -4Δp/R       = {-4 * J / radius:.10e}   (rel. diff {abs(float(dJ) / (-4 * J) - 1):.1e})")

    q = out.q
    i = SETUP.nz // 2
    ub = float(bulk_velocity(jnp.asarray(q), mesh, i))
    r = np.asarray(mesh.cell_center[i, :, 1])
    z = np.asarray(mesh.cell_center[:, 0, 0])
    vol = np.asarray(mesh.volume)
    p_mean = np.sum(q[..., P] * vol, 1) / np.sum(vol, 1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rr = np.linspace(0, 1, 100)
    ax[0].plot(2 * (1 - rr ** 2), rr, "k-", label="Hagen-Poiseuille")
    ax[0].plot(q[i, :, U] / ub, r, "o", color="C3", ms=5, label="JAX FV solver")
    ax[0].set_xlabel("u / ū")
    ax[0].set_ylabel("r / R")
    ax[0].set_title(f"Mid-pipe velocity profile ({SETUP.nz}×{SETUP.nr} cells)")
    ax[0].legend()

    ax[1].plot(z, p_mean, "o", color="C3", ms=4, label="JAX FV solver")
    slope = -8 * FLOW.mu_ref * ub
    zl = np.array([z[0], SETUP.length])
    ax[1].plot(zl, slope * (zl - SETUP.length), "k-", label="dp/dz = -8μū/R²")
    ax[1].set_xlabel("z / R")
    ax[1].set_ylabel("p' (non-dim.)")
    ax[1].set_title("Cross-section mean pressure")
    ax[1].legend()

    ax[2].semilogy(np.array(out.history) / out.history[0], "o-", color="C0")
    ax[2].set_xlabel("Newton iteration")
    ax[2].set_ylabel("||R|| / ||R₀||")
    ax[2].set_title("Newton convergence (exact coloured Jacobian)")
    ax[2].text(0.05, 0.05, f"adjoint dΔp/dR = {float(dJ):.6e}\nfinite diff.     = {fd:.6e}\n"
               f"-4Δp/R (theory) = {-4 * J:.6e}", transform=ax[2].transAxes, family="monospace", fontsize=8)
    ax[2].grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    outdir = Path(__file__).parent / "output"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / "pipe.png", dpi=150)
    print(f"wrote {outdir / 'pipe.png'}")


if __name__ == "__main__":
    main()
