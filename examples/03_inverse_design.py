"""First gradient-based shape optimization: inverse design of a duct wall (known answer).

1. Pick a "true" wall (a smooth contraction), solve the flow, and record the axis pressure p_target(z).
2. Start from a straight pipe and minimize

       J(α) = Σ_i (p_axis,i(α) - p_target,i)^2 Δz_i / Σ_i p_target,i^2 Δz_i

   with L-BFGS-B, using the discrete-adjoint gradient.
3. The optimizer must recover the true wall and drive J to ~0.

Wall parameterization: α holds the wall radii at K equally spaced control stations z_k (k = 1..K);
the inlet radius is fixed at 1 and the wall is piecewise linear between stations.

Non-dimensional set-up as in 01_pipe.py: length 6, inlet radius 1, Re_D = 50, mean inlet velocity 0.01.

Run:  python examples/03_inverse_design.py   ->  examples/output/inverse_design.png
"""

import time
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import nozzle_opt  # noqa: F401
from nozzle_opt.adjoint import adjoint_gradient
from nozzle_opt.boundary import BoundaryData
from nozzle_opt.cases import initial_state
from nozzle_opt.gas import P, FlowParams
from nozzle_opt.geometry import geometric_nodes
from nozzle_opt.jacobian import build_coloring
from nozzle_opt.mesh import make_mesh
from nozzle_opt.residual import residual, spectral_radius
from nozzle_opt.solver import solve_steady

LENGTH, NZ, NR, BETA = 6.0, 48, 16, 1.5
N_CTRL = 6
MEAN_U = 0.01
FLOW = FlowParams(mu_ref=MEAN_U * 2.0 / 50.0)   # Re_D = 50 at the inlet
COLORING = build_coloring(NZ, NR)
Z_NODES = geometric_nodes(0.0, LENGTH, NZ)
Z_CTRL = jnp.linspace(0.0, LENGTH, N_CTRL + 1)  # station 0 is the fixed inlet


def wall_radius(alpha):
    """Piecewise-linear wall through (z_0, 1), (z_1, α_1), ..., (z_K, α_K)."""
    return jnp.interp(Z_NODES, Z_CTRL, jnp.concatenate([jnp.ones(1), alpha]))


def problem(alpha):
    mesh = make_mesh(Z_NODES, wall_radius(alpha), NR, BETA)
    r_face = mesh.face_center_i[0, :, 1]
    bc = BoundaryData(inlet_u=2.0 * MEAN_U * (1.0 - r_face ** 2), inlet_v=jnp.zeros(NR),
                      inlet_T=jnp.ones(NR), outlet_p=0.0)
    return mesh, bc


def residual_of(q, alpha):
    mesh, bc = problem(alpha)
    return residual(q, mesh, bc, FLOW)


def solve(alpha, q0=None):
    mesh, bc = problem(alpha)
    q0 = initial_state(mesh, bc) if q0 is None else q0
    return solve_steady(lambda q: residual_of(q, alpha), q0, COLORING,
                        lambda q: spectral_radius(q, mesh, FLOW), FLOW)


DZ = Z_NODES[1:] - Z_NODES[:-1]


def make_objective(p_target):
    norm = jnp.sum(p_target ** 2 * DZ)

    def objective(q, alpha):
        return jnp.sum((q[:, 0, P] - p_target) ** 2 * DZ) / norm
    return objective


def main():
    alpha_true = jnp.asarray(1.0 - 0.3 * np.sin(0.5 * np.pi * np.arange(1, N_CTRL + 1) / N_CTRL) ** 2)
    alpha_init = jnp.ones(N_CTRL)

    true = solve(alpha_true)
    assert true.converged
    p_target = jnp.asarray(true.q[:, 0, P])
    objective = make_objective(p_target)

    state = {"q": None, "n": 0}
    history = []

    def value_and_grad(a):
        a = jnp.asarray(a)
        out = solve(a, state["q"])                      # warm start from the previous design
        if not out.converged:
            out = solve(a)                              # fall back to a cold start
        assert out.converged, "Newton failed"
        state["q"], state["n"] = out.q, state["n"] + 1
        J, dJ = adjoint_gradient(objective, residual_of, jnp.asarray(out.q), a, out.lu)
        history.append((J, float(jnp.max(jnp.abs(a - alpha_true))), len(out.history) - 1))
        print(f"  eval {state['n']:3d}  J = {J:.3e}  max|α-α*| = {history[-1][1]:.2e}  newton its = {history[-1][2]}")
        return J, np.asarray(dJ, dtype=np.float64)

    # --- gradient check at the starting design (all components, central differences) ---
    J0, g0 = value_and_grad(alpha_init)
    q_init = state["q"].copy()
    h, fd = 1e-5, []
    for k in range(N_CTRL):
        e = jnp.zeros(N_CTRL).at[k].set(h)
        Jp = float(objective(jnp.asarray(solve(alpha_init + e).q), alpha_init + e))
        Jm = float(objective(jnp.asarray(solve(alpha_init - e).q), alpha_init - e))
        fd.append((Jp - Jm) / (2 * h))
    fd = np.array(fd)
    print("\ngradient check at the straight pipe")
    print("  adjoint:", np.array2string(g0, precision=8))
    print("  FD     :", np.array2string(fd, precision=8))
    print(f"  max rel. diff = {np.max(np.abs(g0 / fd - 1)):.1e}\n")

    # --- optimization ---
    history.clear()
    state["n"] = 0
    t0 = time.time()
    res = minimize(value_and_grad, np.asarray(alpha_init), jac=True, method="L-BFGS-B",
                   bounds=[(0.4, 1.6)] * N_CTRL, options={"maxiter": 100, "ftol": 1e-16, "gtol": 1e-12})
    wall_time = time.time() - t0
    print(f"\n{res.message}")
    print(f"iterations {res.nit}, flow+adjoint solves {res.nfev}, {wall_time:.0f} s")
    print(f"J: {J0:.3e} -> {res.fun:.3e}")
    print("α true :", np.array2string(np.asarray(alpha_true), precision=6))
    print("α found:", np.array2string(res.x, precision=6))
    print(f"max |α - α_true| = {np.max(np.abs(res.x - np.asarray(alpha_true))):.2e}")

    # --- figure ---
    zc = 0.5 * np.asarray(Z_NODES[1:] + Z_NODES[:-1])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(Z_NODES, wall_radius(alpha_init), "--", color="gray", label="start (straight pipe)")
    ax[0].plot(Z_NODES, wall_radius(alpha_true), "k-", lw=3, label="true wall")
    ax[0].plot(Z_NODES, wall_radius(jnp.asarray(res.x)), "o", color="C3", ms=3, label="recovered")
    ax[0].set_ylim(0, 1.1)
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("wall radius")
    ax[0].set_title("Wall shape")
    ax[0].legend()

    ax[1].plot(zc, q_init[:, 0, P], "--", color="gray", label="start")
    ax[1].plot(zc, p_target, "k-", lw=3, label="target")
    ax[1].plot(zc, state["q"][:, 0, P], "o", color="C3", ms=3, label="optimized")
    ax[1].set_xlabel("z")
    ax[1].set_ylabel("axis gauge pressure p'")
    ax[1].set_title("Axis pressure")
    ax[1].legend()

    Js = np.array([h_[0] for h_ in history])
    err = np.array([h_[1] for h_ in history])
    ax[2].semilogy(Js, "o-", label="J (pressure mismatch)")
    ax[2].semilogy(err, "s-", label="max |α - α_true|")
    ax[2].set_xlabel("flow + adjoint solve")
    ax[2].set_title("L-BFGS-B convergence")
    ax[2].grid(True, which="both", alpha=0.3)
    ax[2].legend()
    fig.tight_layout()

    outdir = Path(__file__).parent / "output"
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / "inverse_design.png", dpi=150)
    print(f"wrote {outdir / 'inverse_design.png'}")


if __name__ == "__main__":
    main()
