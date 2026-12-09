"""Gradient-only optimization (L-BFGS-B with adjoint gradients) of the paper's Score over the paper's design family
(circular-arc wall), x = [β, L_in, θ], starting from Case 10.

Usage: python studies/optimize_family_gradient.py DATA_DIR TAG THETA_MIN_DEG     (theta20 20, or theta5 5)
Reads  case10_state.npy
Writes family_gradient_TAG.json (one record per evaluation), family_gradient_TAG_states.npy,
       family_gradient_TAG_best_design.npy, family_gradient_TAG_best_state.npy"""
import json, sys, time
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
from nozzle_opt.optimize import Problem, L_REF, THETA_REF
S = sys.argv[1]; tag = sys.argv[2]; th_lo = float(sys.argv[3])
setup = NozzleSetup(); sol = Solver(setup); d = log_spaced_diameters(20)
scale = np.array([1.0, L_REF, THETA_REF])
BOUNDS = [(-1.0, 1.0), (1e-3 / R_N / L_REF, 20e-3 / R_N / L_REF), (np.deg2rad(th_lo) / THETA_REF, np.deg2rad(58.0) / THETA_REF)]
MOVE = np.array([0.3, 0.3, 0.15])
hard = jax.jit(lambda q, x: score_hard(q, x, setup, d, 64)); paper = jax.jit(lambda q, x: score_paper(q, x, setup, d))
def extra(q, x):
    sh, _ = hard(q, x); sp, Pp = paper(q, x)
    return dict(score_count=float(sh), score=float(sp), P=np.asarray(Pp).tolist(), kappa=float(mid_diameter_ratio(x)))
pb = Problem(lambda q, x: -score_paper(q, x, setup, d)[0], sol, scale=scale); pb.cold_fallback = False
y = np.array([0.0, 1.0, 1.0]); pb.q = np.load(S + "/case10_state.npy")
best = dict(J=np.inf); Q = []; rnd = 0
def f(yy):
    J, g = pb.value_and_grad(yy, extra)
    if J < 1e2:
        r = pb.log[-1]; r["round"] = rnd; r["best"] = bool(J < best["J"]); Q.append(pb.q.copy())
        if J < best["J"]: best.update(J=J, y=np.array(yy), q=pb.q.copy())
        print(f"eval {len(pb.log)} round {rnd} Score={-J:.4f} count={r['score_count']:.3f} beta={yy[0]:.3f} kappa={r['kappa']:.3f} L_in={yy[1]*5:.2f}mm theta={yy[2]*20:.2f} grad={np.round(g, 3)} mdot_err={r['mdot_error']:.3f} {r['seconds']:.0f}s", flush=True)
        json.dump(pb.log, open(S + f"/family_gradient_{tag}.json", "w")); np.save(S + f"/family_gradient_{tag}_states.npy", np.array(Q))
    else:
        pb.q = best["q"].copy()
    return J, g
f(y); stall = 0
for rnd in range(1, 16):
    J0 = best["J"]
    bnds = [(max(lo, v - m), min(hi, v + m)) for (lo, hi), v, m in zip(BOUNDS, y, MOVE)]
    res = minimize(f, y, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=6, ftol=1e-10, gtol=1e-8))
    y = best["y"]; pb.q = best["q"].copy()
    print(f"  round {rnd}: {-J0:.4f} -> {-best['J']:.4f} ({res.message})", flush=True)
    stall = stall + 1 if J0 - best["J"] < 2e-3 else 0
    if stall >= 2: break
np.save(S + f"/family_gradient_{tag}_best_design.npy", y); np.save(S + f"/family_gradient_{tag}_best_state.npy", best["q"])
print("DONE", np.round(y, 4), -best["J"], flush=True)
