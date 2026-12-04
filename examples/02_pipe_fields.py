"""CFD field plots for the low-Mach pipe (Re_D = 50, M ≈ 0.008).

Case A: fully developed (parabolic inlet), the case used by the tests and examples/01_pipe.py.
Case B: developing flow (uniform inlet) in a longer pipe. The centreline velocity is
        compared with the laminar entrance-length correlation of Durst et al. (2005):
        L_e / D = [0.619^1.6 + (0.0567 Re_D)^1.6]^(1/1.6), with L_e where u_cl = 0.99 u_cl,∞.

Run:  python examples/02_pipe_fields.py   ->  examples/output/pipe_fields_*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import nozzle_opt  # noqa: F401
from nozzle_opt.cases import PipeSetup, initial_state, pipe_problem
from nozzle_opt.gas import P, U, V, T, FlowParams
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

RE_D, MEAN_U = 50.0, 0.01
FLOW = FlowParams(mu_ref=MEAN_U * 2.0 / RE_D)
OUT = Path(__file__).parent / "output"


def solve(setup, uniform_inlet=False):
    mesh, bc = pipe_problem(1.0, setup)
    if uniform_inlet:
        bc = bc._replace(inlet_u=MEAN_U * np.ones(setup.nr))
    out = solve_steady(lambda q: residual(q, mesh, bc, FLOW), initial_state(mesh, bc),
                       build_coloring(*mesh.shape), lambda q: spectral_radius(q, mesh, FLOW), FLOW,
                       verbose=True)
    assert out.converged
    return mesh, out


def field(ax, mesh, values, title, cmap="viridis", label=""):
    """Cell field on the z-r plane, mirrored about the axis so the whole pipe section is shown."""
    z, r = np.asarray(mesh.node[..., 0]), np.asarray(mesh.node[..., 1])
    vmin, vmax = np.min(values), np.max(values)
    for sign in (1, -1):
        pc = ax.pcolormesh(z, sign * r, values, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    ax.axhline(0, color="w", lw=0.5, ls="--")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("r / R")
    plt.colorbar(pc, ax=ax, label=label, shrink=0.9, pad=0.01)


def case_a():
    setup = PipeSetup(nz=48, nr=16)
    mesh, out = solve(setup)
    q = out.q
    fig, ax = plt.subplots(4, 1, figsize=(8, 10))
    field(ax[0], mesh, q[..., U] / MEAN_U, "Axial velocity u / ū", "viridis", "u/ū")
    field(ax[1], mesh, q[..., P] / (0.5 * MEAN_U ** 2), "Gauge pressure p' / (½ρū²)", "plasma", "p'/(½ρū²)")
    field(ax[2], mesh, q[..., V] / MEAN_U, "Radial velocity v / ū (ideally 0)", "RdBu_r", "v/ū")
    field(ax[3], mesh, (q[..., T] - 1.0) * 1e6, "Temperature change (T - T_in)/T_in × 10⁶", "coolwarm", "×10⁻⁶")
    ax[3].set_xlabel("z / R   (flow →)")
    fig.suptitle(f"Case A: fully developed pipe flow, Re_D = {RE_D:.0f}, M = {MEAN_U / np.sqrt(1.4):.4f}, "
                 f"{setup.nz}×{setup.nr} cells", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "pipe_fields_developed.png", dpi=150)


def case_b():
    setup = PipeSetup(length=20.0, nz=120, nr=24, beta=2.0)
    mesh, out = solve(setup, uniform_inlet=True)
    q = out.q
    z = np.asarray(mesh.cell_center[:, 0, 0])
    u_cl = q[:, 0, U]
    u_inf = u_cl[-10]                                   # nearly developed value
    L_e_durst = 2.0 * (0.619 ** 1.6 + (0.0567 * RE_D) ** 1.6) ** (1 / 1.6)   # in units of R (D = 2R)
    L_e_cfd = np.interp(0.99, u_cl / u_inf, z)

    fig = plt.figure(figsize=(11, 7.5))
    ax0 = fig.add_subplot(3, 1, 1)
    field(ax0, mesh, q[..., U] / MEAN_U, "Axial velocity u / ū (uniform inlet → parabolic)", "viridis", "u/ū")
    ax1 = fig.add_subplot(3, 1, 2)
    field(ax1, mesh, q[..., P] / (0.5 * MEAN_U ** 2), "Gauge pressure p' / (½ρū²)", "plasma", "p'/(½ρū²)")
    ax1.set_xlabel("z / R   (flow →)")
    ax2 = fig.add_subplot(3, 2, 5)
    ax2.plot(z, u_cl / MEAN_U, "C3-", label="centreline, JAX FV")
    ax2.axhline(2.0, color="k", lw=0.8, ls=":", label="Poiseuille (2ū)")
    ax2.axvline(L_e_durst, color="k", ls="--", lw=1, label=f"Durst et al. L_e = {L_e_durst:.2f} R")
    ax2.axvline(L_e_cfd, color="C3", ls="--", lw=1, label=f"CFD L_e = {L_e_cfd:.2f} R")
    ax2.set_xlabel("z / R")
    ax2.set_ylabel("u_cl / ū")
    ax2.legend(fontsize=7)
    ax2.set_title("Centreline velocity development", fontsize=10)
    ax3 = fig.add_subplot(3, 2, 6)
    rr = np.asarray(mesh.cell_center[0, :, 1])
    for zz, c in zip((0.5, 2.0, 4.0, 15.0), ("C0", "C1", "C2", "C4")):
        i = int(np.argmin(np.abs(z - zz)))
        ax3.plot(q[i, :, U] / MEAN_U, rr, "o-", ms=3, color=c, label=f"z = {z[i]:.1f} R")
    ax3.plot(2 * (1 - np.linspace(0, 1, 50) ** 2), np.linspace(0, 1, 50), "k:", label="Poiseuille")
    ax3.set_xlabel("u / ū")
    ax3.set_ylabel("r / R")
    ax3.legend(fontsize=7)
    ax3.set_title("Velocity profiles", fontsize=10)
    fig.suptitle(f"Case B: developing pipe flow, Re_D = {RE_D:.0f}, {setup.nz}×{setup.nr} cells, "
                 f"Newton iterations = {len(out.history) - 1}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "pipe_fields_developing.png", dpi=150)
    print(f"entrance length: CFD {L_e_cfd:.3f} R, Durst {L_e_durst:.3f} R "
          f"({100 * (L_e_cfd / L_e_durst - 1):+.1f}%)")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    case_a()
    case_b()
    print(f"wrote {OUT}/pipe_fields_*.png")
