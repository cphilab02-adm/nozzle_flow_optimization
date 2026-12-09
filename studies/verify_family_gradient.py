"""Fine-mesh (240 x 40) check of the gradient-only optimum for θ ≥ 20°, against Case 10 on both meshes.

Usage: python studies/verify_family_gradient.py DATA_DIR
Reads  case10_state.npy, case10_state_fine.npy, family_gradient_theta20_best_design.npy, family_gradient_theta20_best_state.npy
Writes family_gradient_theta20_fine.json, family_gradient_theta20_best_state_fine.npy"""
import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; d = log_spaced_diameters(20)
work, fine = NozzleSetup(), NozzleSetup(n_conv=144, n_throat=96, nr=40); SF = Solver(fine)
sc = np.array([1.0, 5e-3 / R_N, np.pi / 9]); x0 = np.array([0.0, 1.0, 1.0]) * sc; xb = np.load(S + "/family_gradient_theta20_best_design.npy") * sc
V = {}
def rec(tag, q, x, st):
    q, x = jnp.asarray(q), jnp.asarray(x)
    sp, Pp = score_paper(q, x, st, d); sh, Ph = score_hard(q, x, st, d, 256)
    V[tag] = dict(score=float(sp), score_count=float(sh), P=np.asarray(Pp).tolist(), P_count=np.asarray(Ph).tolist(), **diagnostics(np.asarray(q), x, st))
    print(tag, round(float(sp), 3), round(float(sh), 3), V[tag]["p_inlet_kPa"], V[tag]["mach_exit_axis"], V[tag]["mdot_error"], flush=True)
    json.dump(V, open(S + "/family_gradient_theta20_fine.json", "w"))
rec("case10_work", np.load(S + "/case10_state.npy"), x0, work); rec("opt_work", np.load(S + "/family_gradient_theta20_best_state.npy"), xb, work)
qf = np.load(S + "/case10_state_fine.npy"); rec("case10_fine", qf, x0, fine)
for t in (0.34, 0.67, 1.0):
    for cfl0 in (1e6, 1e3, 50.0):
        qn, lu, h, ok = SF.solve(jnp.asarray(x0 + t * (xb - x0)), qf, 1.0, cfl0=cfl0, max_iter=80)
        if ok: break
    print("fine step", t, ok, flush=True)
    if not ok: break
    qf = qn
if ok: np.save(S + "/family_gradient_theta20_best_state_fine.npy", qf); rec("opt_fine", qf, xb, fine)
print("DONE", flush=True)
