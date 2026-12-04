"""Phase 3: the paper's Case 10 nozzle (straight-cone approximation) at its operating conditions.

Paper (Li et al. 2025, Sec. 2.1 and Fig. 5): laminar compressible flow, inlet mass flow 1.2 slm,
outlet static pressure 68 kPa, inlet ≈ atmospheric (≈102 kPa), throat velocity ≈ 274 m/s for Case 10.

The mass flow is ramped up by continuation. We report:
  1. inlet pressure vs mass flow, with the isentropic limits for this throat;
  2. the solution whose inlet pressure matches the paper's ≈102 kPa (fields in SI units, like Fig. 5);
  3. a mesh-refinement check at that point.

Run:  python examples/04_nozzle_case10.py   ->  examples/output/nozzle_case10_*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import nozzle_opt  # noqa: F401
from nozzle_opt.cases import (NozzleSetup, nozzle_flow_params, nozzle_initial_state, nozzle_problem,
                              nozzle_reference)
from nozzle_opt.gas import P, U, V, T
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import continuation, make_steady_solver

OUT = Path(__file__).parent / "output"
GAMMA, R_GAS = 1.4, 287.05
P_TARGET = 102e3                     # paper: inlet ≈ atmospheric


def build(setup):
    flow = nozzle_flow_params(setup)
    R_of = lambda q, f: residual(q, *nozzle_problem(f, setup), flow)
    lam_of = lambda q, f: spectral_radius(q, nozzle_problem(f, setup)[0], flow)
    mesh, bc = nozzle_problem(0.05, setup)
    solve = make_steady_solver(R_of, lam_of, build_coloring(*mesh.shape), flow, cfl0=50.0, max_iter=150)
    return solve, nozzle_initial_state(mesh, bc), flow


def summary(q, setup, f):
    ref = nozzle_reference(setup)
    mesh, _ = nozzle_problem(f, setup)
    w = np.asarray(mesh.volume[0])
    p_in = (1.0 + np.sum(q[0, :, P] * w) / np.sum(w)) * setup.p_out
    speed = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2)
    return dict(f=f, slm=f * setup.flow_slm, mdot=f * setup.flow_slm * 1e-3 / 60 * setup.rho_std,
                p_in=p_in, u_max=speed.max() * ref.velocity,
                M_max=(speed / np.sqrt(GAMMA * q[..., T])).max())


def solve_to_target(solve, ramp, setup):
    """Starting from the ramp, secant-iterate the mass fraction until the inlet pressure is P_TARGET."""
    f_list = [f for f, _ in ramp]
    p_list = [summary(out.q, setup, f)["p_in"] for f, out in ramp]
    k = int(np.argmin(np.abs(np.array(p_list) - P_TARGET)))
    f1, q, p1 = f_list[k], ramp[k][1].q, p_list[k]
    f0, p0 = f_list[k - 1], p_list[k - 1]
    out = ramp[k][1]
    for _ in range(5):
        if abs(p1 - P_TARGET) < 20.0:
            break
        f2 = f1 + (P_TARGET - p1) * (f1 - f0) / (p1 - p0)
        out = continuation(solve, q, [f2])[-1][1]
        q, p2 = out.q, summary(out.q, setup, f2)["p_in"]
        f0, p0, f1, p1 = f1, p1, f2, p2
    return f1, out


def isentropic_mass_flow(p0, T0, area, p_exit):
    """Inviscid mass flow through `area` from stagnation (p0, T0) to p_exit; choked if p_exit/p0 < 0.528."""
    pr = np.maximum(p_exit / p0, (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)))
    M = np.sqrt(2 / (GAMMA - 1) * (pr ** (-(GAMMA - 1) / GAMMA) - 1))
    return area * p0 * np.sqrt(GAMMA / (R_GAS * T0)) * M * (1 + 0.5 * (GAMMA - 1) * M ** 2) ** (
        -(GAMMA + 1) / (2 * (GAMMA - 1)))


def plot_fields(q, setup, f, title, path):
    ref = nozzle_reference(setup)
    mesh, _ = nozzle_problem(f, setup)
    zn = np.asarray(mesh.node[..., 0]) * ref.length * 1e3
    rn = np.asarray(mesh.node[..., 1]) * ref.length * 1e3
    speed = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2) * ref.velocity
    Mach = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2) / np.sqrt(GAMMA * q[..., T])
    p_kpa = (1.0 + q[..., P]) * setup.p_out / 1e3
    T_K = q[..., T] * setup.T_in
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.5))
    for a, val, name, cmap in ((ax[0, 0], speed, "Velocity magnitude [m/s]", "coolwarm"),
                               (ax[0, 1], p_kpa, "Pressure [kPa]", "coolwarm"),
                               (ax[1, 0], Mach, "Mach number", "viridis"),
                               (ax[1, 1], T_K, "Temperature [K]", "plasma")):
        for s in (1, -1):
            pc = a.pcolormesh(zn, s * rn, val, cmap=cmap, shading="flat", vmin=val.min(), vmax=val.max())
        a.set_aspect("equal")
        a.set_title(f"{name}: {val.min():.1f} … {val.max():.1f}", fontsize=10)
        a.set_xlabel("z [mm]  (flow →)")
        a.set_ylabel("r [mm]")
        plt.colorbar(pc, ax=a, shrink=0.85)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    setup = NozzleSetup(n_converging=60, n_throat=40, nr=32)
    solve, q0, flow = build(setup)

    # 1) full ramp to the paper's stated 1.2 slm
    print("ramp to 1.2 slm:")
    ramp = continuation(solve, q0, [0.05, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.0], verbose=True)
    table = [summary(out.q, setup, f) for f, out in ramp]
    for row in table:
        print(f"  {row['slm']:.3f} slm: p_in = {row['p_in'] / 1e3:6.1f} kPa, u_max = {row['u_max']:6.1f} m/s, "
              f"M_max = {row['M_max']:.3f}")
    full = ramp[-1][1]
    plot_fields(full.q, setup, 1.0, f"Case 10 at the stated 1.2 slm ({setup.rho_std} kg/m³ per standard litre), "
                f"{setup.n_converging + setup.n_throat}×{setup.nr} cells", OUT / "nozzle_case10_1p2slm.png")

    # 2) operating point matching the paper's inlet pressure ≈ 102 kPa
    f_star, out_star = solve_to_target(solve, ramp, setup)
    star = summary(out_star.q, setup, f_star)
    print(f"p_in = 102 kPa at {star['slm']:.3f} slm: u_max = {star['u_max']:.1f} m/s, M_max = {star['M_max']:.3f}")
    plot_fields(out_star.q, setup, f_star, f"Case 10 at inlet p ≈ 102 kPa (paper's stated inlet state): "
                f"{star['slm']:.3f} slm", OUT / "nozzle_case10_102kPa.png")

    # 3) mesh refinement at that mass flow
    fine = NozzleSetup(n_converging=90, n_throat=60, nr=48)
    solve_f, q0_f, _ = build(fine)
    runs = continuation(solve_f, q0_f, [0.05, 0.2, 0.4, 0.6, f_star], verbose=True)
    star_f = summary(runs[-1][1].q, fine, f_star)
    print(f"mesh check at {star['slm']:.3f} slm: coarse p_in {star['p_in'] / 1e3:.2f} kPa, u_max {star['u_max']:.1f}; "
          f"fine p_in {star_f['p_in'] / 1e3:.2f} kPa, u_max {star_f['u_max']:.1f}")

    # 4) inlet pressure vs mass flow, with isentropic limits
    T0 = setup.T_in
    area = np.pi * setup.nozzle.R_n ** 2
    p0s = np.linspace(68.5e3, 140e3, 300)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([r["mdot"] * 1e5 for r in table], [r["p_in"] / 1e3 for r in table], "o-", color="C3",
            label=f"JAX CFD ({setup.n_converging + setup.n_throat}×{setup.nr})")
    ax.plot(star_f["mdot"] * 1e5, star_f["p_in"] / 1e3, "s", color="C0", ms=8,
            label=f"JAX CFD, fine mesh ({fine.n_converging + fine.n_throat}×{fine.nr})")
    ax.plot(isentropic_mass_flow(p0s, T0, area, setup.p_out) * 1e5, p0s / 1e3, "k-",
            label="isentropic (inviscid), exit at 68 kPa")
    ax.plot(isentropic_mass_flow(p0s, T0, area, 0.0) * 1e5, p0s / 1e3, "k--", label="choked limit (max possible)")
    for rho, lab, y in ((1.293, "0 °C", 72), (1.204, "20 °C", 78)):
        ax.axvline(1.2e-3 / 60 * rho * 1e5, color="gray", ls=":", lw=1)
        ax.text(1.2e-3 / 60 * rho * 1e5, y, f" 1.2 slm ({lab})", fontsize=7, color="gray")
    ax.plot(1.2e-3 / 60 * 1.293 * 1e5, 102, "*", color="k", ms=14, label="paper's stated state (1.2 slm, ≈102 kPa)")
    ax.set_xlabel("mass flow [10⁻⁵ kg/s]")
    ax.set_ylabel("inlet pressure [kPa]")
    ax.set_title("Case 10: inlet pressure needed to drive the mass flow")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "nozzle_case10_pressure_vs_flow.png", dpi=150)
    print(f"wrote {OUT}/nozzle_case10_*.png")


if __name__ == "__main__":
    main()
