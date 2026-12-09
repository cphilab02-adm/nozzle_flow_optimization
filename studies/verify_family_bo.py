"""Fine-mesh check of the three polished designs from Bayesian optimization with θ ≥ 20°, reached by stepping the
fine-mesh flow from the gradient-only optimum.

Usage: python studies/verify_family_bo.py DATA_DIR      (run verify_family_gradient.py first)
Reads  family_bo_theta20_polish.json, family_gradient_theta20_best_design.npy, family_gradient_theta20_best_state_fine.npy
Writes family_bo_theta20_fine.json"""
import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; d = log_spaced_diameters(20); fine = NozzleSetup(n_conv=144, n_throat=96, nr=40); SF = Solver(fine)
sc = np.array([1.0, 5e-3 / R_N, np.pi / 9]); G = json.load(open(S + "/family_bo_theta20_polish.json"))
ya = np.load(S + "/family_gradient_theta20_best_design.npy"); q = np.load(S + "/family_gradient_theta20_best_state_fine.npy"); out = {}
for g in G:
    yb = np.array(g["y"]); n = int(np.ceil(np.abs(yb - ya).max() / 0.15)); ok = True
    for t in np.linspace(0, 1, n + 1)[1:]:
        for cfl0 in (1e6, 1e3, 50.0):
            qq, lu, h, ok = SF.solve(jnp.asarray((ya + t * (yb - ya)) * sc), q, 1.0, cfl0=cfl0, max_iter=80)
            if ok: break
        if not ok: break
        q = qq
    if not ok: print("fail", yb); continue
    ya = yb; x = jnp.asarray(yb * sc); sp, Pp = score_paper(jnp.asarray(q), x, fine, d); sh, _ = score_hard(jnp.asarray(q), x, fine, d, 256)
    dg = diagnostics(q, x, fine); out[str(np.round(yb, 4).tolist())] = dict(y=yb.tolist(), work=g["score"], fine=float(sp), fine_count=float(sh), P=np.asarray(Pp).tolist(), **dg)
    print(np.round(yb, 3), "work", round(g["score"], 3), "fine paper-P", round(float(sp), 3), "count256", round(float(sh), 3), "mdot_err", round(dg["mdot_error"], 3), flush=True)
    json.dump(out, open(S + "/family_bo_theta20_fine.json", "w"))
