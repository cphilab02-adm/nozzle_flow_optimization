"""Phase 2: compressible laminar pipe flow compared with 1D friction-flow (Fanno-type) theory.

1D reference models (adiabatic wall, constant viscosity, G = ρ ū constant, D = 2R):
    momentum:  β G dū/dx + dp/dx = -32 μ ū / D²      (laminar wall shear τ_w = 8 μ ū / D)
    energy:    γ/(γ-1) dT/dx + α ū dū/dx = 0
* classic Fanno flow:            β = α = 1   (uniform profile, f = 16/Re)
* Fanno + profile factors:       β = 4/3, α = 2 (parabolic profile's momentum and kinetic-energy flux factors)

Neither model includes radial temperature/density variation (viscous heating at the wall,
expansion cooling in the core). So the CFD should match the profile-corrected model as M -> 0,
with the gap growing like M². The Mach sweep below checks exactly that.

Run:  python examples/03_pipe_fanno.py   ->  examples/output/pipe_fanno*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import nozzle_opt  # noqa: F401
from nozzle_opt.cases import PipeSetup, initial_state, pipe_problem
from nozzle_opt.gas import P, U, V, T, FlowParams
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

GAMMA = 1.4
RE_D = 100.0          # based on inlet velocity and ρ = 1 (actual Re follows from the solved inlet density)
LENGTH = 14.0
OUT = Path(__file__).parent / "output"


def solve_pipe(M_in, nr):
    mean_u = M_in * np.sqrt(GAMMA)
    setup = PipeSetup(length=LENGTH, nz=7 * nr, nr=nr, volume_flow=mean_u * np.pi)
    flow = FlowParams(gamma=GAMMA, mu_ref=mean_u * 2.0 / RE_D)
    mesh, bc = pipe_problem(1.0, setup)
    q0 = initial_state(mesh, bc, pressure_gradient=8.0 * flow.mu_ref * mean_u)   # Poiseuille guess
    out = solve_steady(lambda q: residual(q, mesh, bc, flow), q0, build_coloring(*mesh.shape),
                       lambda q: spectral_radius(q, mesh, flow), flow, cfl0=100.0)
    assert out.converged
    return mesh, out, flow


def bulk(q, mesh, flow):
    """Per-column bulk quantities: area-mean p, mass-weighted T, mass flux G = ρū, bulk Mach."""
    vol = np.asarray(mesh.volume)
    dz = np.diff(np.asarray(mesh.node[:, 0, 0]))[:, None]
    p = flow.p_offset + q[..., P]
    rho_u = p / q[..., T] * q[..., U]
    area = np.sum(vol / dz, 1)                                   # ∫ r dr = R²/2 (per radian)
    G = np.sum(rho_u * vol / dz, 1) / area
    p_mean = np.sum(p * vol, 1) / np.sum(vol, 1)
    T_b = np.sum(rho_u * q[..., T] * vol, 1) / np.sum(rho_u * vol, 1)
    M_b = (G * T_b / p_mean) / np.sqrt(GAMMA * T_b)
    return p_mean, T_b, G, M_b


def friction_flow_1d(z0, z1, p0, T0, G, mu, beta, alpha, D=2.0):
    """Integrate the 1D model above from (p0, T0); returns z, Mach, p."""
    cp = GAMMA / (GAMMA - 1)

    def rhs(x, y):
        p, T_ = y
        u = G * T_ / p                                          # dū = G (dT/p - T dp/p²)
        A = np.array([[1.0 - beta * G * G * T_ / p**2, beta * G * G / p],
                      [-alpha * u * G * T_ / p**2, cp + alpha * u * G / p]])
        return np.linalg.solve(A, [-32.0 * mu * u / D**2, 0.0])

    zs = np.linspace(z0, z1, 400)
    sol = solve_ivp(rhs, (z0, z1), [p0, T0], t_eval=zs, rtol=1e-10, atol=1e-12)
    p, T_ = sol.y
    return sol.t, (G * T_ / p) / np.sqrt(GAMMA * T_), p


def compare(mesh, out, flow):
    p_m, T_b, G, M_b = bulk(out.q, mesh, flow)
    z = np.asarray(mesh.cell_center[:, 0, 0])
    models = {name: friction_flow_1d(z[0], z[-1], p_m[0], T_b[0], G[0], flow.mu_ref, b, a)
              for name, (b, a) in {"classic": (1.0, 1.0), "profile": (4.0 / 3.0, 2.0)}.items()}
    dev = {name: np.max(np.abs(np.interp(z, zm, pm) - p_m)) / (p_m[0] - p_m[-1])
           for name, (zm, Mm, pm) in models.items()}
    return z, p_m, M_b, G, models, dev


def main():
    OUT.mkdir(exist_ok=True)

    # 1) Mach sweep at fixed Re: deviation from the profile-corrected model should scale like M^2
    sweep = []
    for M_in in (0.05, 0.1, 0.2, 0.3):
        mesh, out, flow = solve_pipe(M_in, 16)
        z, p_m, M_b, G, models, dev = compare(mesh, out, flow)
        sweep.append((M_b[-1], dev["profile"], dev["classic"], len(out.history) - 1))
        print(f"M_in = {M_in:.2f}: M_out = {M_b[-1]:.3f}, Newton its = {len(out.history) - 1:2d}, "
              f"deviation from 1D model: profile-corrected {100 * dev['profile']:.2f}%, "
              f"classic Fanno {100 * dev['classic']:.2f}% of Δp")

    # 2) mesh independence at M_in = 0.3
    fine = {}
    for nr in (12, 24):
        fine[nr] = (solve_pipe(0.3, nr))
        _, _, _, _, _, dev = compare(*fine[nr])
        print(f"M_in = 0.30, {fine[nr][0].shape[0]}×{nr}: deviation (profile-corrected) {100 * dev['profile']:.2f}%")

    mesh, out, flow = fine[24]
    z, p_m, M_b, G, models, dev = compare(mesh, out, flow)
    Re = G[0] * 2.0 / flow.mu_ref

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for nr, c in ((12, "C1"), (24, "C3")):
        zz, pp, MM, *_ = compare(*fine[nr])
        lab = f"CFD {fine[nr][0].shape[0]}×{nr}"
        ax[0].plot(zz, MM, "o", ms=2.5, color=c, label=lab)
        ax[1].plot(zz, pp, "o", ms=2.5, color=c, label=lab)
    for name, style, lab in (("classic", "k:", "classic Fanno"), ("profile", "k-", "Fanno + parabolic-profile factors")):
        zm, Mm, pm = models[name]
        ax[0].plot(zm, Mm, style, label=lab)
        ax[1].plot(zm, pm, style, label=lab)
    ax[0].set_ylabel("bulk Mach number")
    ax[1].set_ylabel("mean pressure p / p_outlet")
    ax[0].set_title(f"M_in = 0.3: friction accelerates the flow (Re_D = {Re:.0f})")
    ax[1].set_title("Pressure drop")
    for a in ax[:2]:
        a.set_xlabel("z / R")
        a.legend(fontsize=7)

    Mo = np.array([s[0] for s in sweep])
    ax[2].loglog(Mo, 100 * np.array([s[1] for s in sweep]), "o-", color="C3", label="vs profile-corrected 1D")
    ax[2].loglog(Mo, 100 * np.array([s[2] for s in sweep]), "s--", color="C0", label="vs classic Fanno")
    ax[2].loglog(Mo, 100 * 0.5 * Mo ** 2, "k:", label="0.5 M² (compressibility effect)")
    ax[2].set_xlabel("outlet bulk Mach number")
    ax[2].set_ylabel("max deviation [% of Δp]")
    ax[2].set_title("Gap to 1D theory → discretization level as M → 0")
    ax[2].legend(fontsize=7)
    ax[2].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "pipe_fanno.png", dpi=150)

    # 3) flow fields at M_in = 0.3
    q = out.q
    Mach = np.sqrt(q[..., U] ** 2 + q[..., V] ** 2) / np.sqrt(GAMMA * q[..., T])
    zn, rn = np.asarray(mesh.node[..., 0]), np.asarray(mesh.node[..., 1])
    fig, ax = plt.subplots(3, 1, figsize=(11, 7))
    for a, val, title, cmap in ((ax[0], Mach, "Local Mach number", "viridis"),
                                (ax[1], flow.p_offset + q[..., P], "Pressure p / p_outlet", "plasma"),
                                (ax[2], q[..., T], "Temperature T / T_inlet (viscous heating at the adiabatic wall,"
                                                   " expansion cooling in the core)", "coolwarm")):
        for s in (1, -1):
            pc = a.pcolormesh(zn, s * rn, val, cmap=cmap, shading="flat", vmin=val.min(), vmax=val.max())
        a.set_aspect("equal")
        a.set_title(title, fontsize=10)
        a.set_ylabel("r / R")
        plt.colorbar(pc, ax=a, shrink=0.8, pad=0.01)
    ax[2].set_xlabel("z / R   (flow →)")
    fig.suptitle(f"Compressible pipe flow, inlet M = 0.3, Re_D = {Re:.0f}, {mesh.shape[0]}×{mesh.shape[1]} cells")
    fig.tight_layout()
    fig.savefig(OUT / "pipe_fanno_fields.png", dpi=150)
    print(f"wrote {OUT}/pipe_fanno*.png")


if __name__ == "__main__":
    main()
