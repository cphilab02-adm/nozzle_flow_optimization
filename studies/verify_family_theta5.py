"""Fine-mesh check of the two optima found with θ ≥ 5° (gradient only: key grad_low; Bayesian optimization then
gradient: key bo_low), reached by stepping the fine-mesh flow from the θ ≥ 20° gradient-only optimum.

Usage: python studies/verify_family_theta5.py DATA_DIR      (run verify_family_gradient.py first)
Reads  family_gradient_theta5_best_design.npy, family_bo_theta5_polish.json,
       family_gradient_theta20_best_design.npy, family_gradient_theta20_best_state_fine.npy
Writes family_theta5_fine.json"""
import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; d = log_spaced_diameters(20); fine = NozzleSetup(n_conv=144, n_throat=96, nr=40); SF = Solver(fine)
sc = np.array([1.0, 5e-3 / R_N, np.pi / 9])
targets = [("grad_low", np.load(S + "/family_gradient_theta5_best_design.npy")), ("bo_low", np.array(json.load(open(S + "/family_bo_theta5_polish.json"))[0]["y"]))]
ya = np.load(S + "/family_gradient_theta20_best_design.npy"); q = np.load(S + "/family_gradient_theta20_best_state_fine.npy"); out = {}
for tag, yb in targets:
    n = int(np.ceil(np.abs(yb - ya).max() / 0.1)); ok = True
    for t in np.linspace(0, 1, n + 1)[1:]:
        for cfl0 in (1e6, 1e3, 50.0):
            qq, lu, h, ok = SF.solve(jnp.asarray((ya + t * (yb - ya)) * sc), q, 1.0, cfl0=cfl0, max_iter=80)
            if ok: break
        if not ok: break
        q = qq
    if not ok: print("fail", tag); continue
    ya = yb; x = jnp.asarray(yb * sc); sp, Pp = score_paper(jnp.asarray(q), x, fine, d); sh, _ = score_hard(jnp.asarray(q), x, fine, d, 256)
    dg = diagnostics(q, x, fine); out[tag] = dict(y=yb.tolist(), score=float(sp), score_count=float(sh), P=np.asarray(Pp).tolist(), kappa=float(mid_diameter_ratio(x)), **dg)
    print(tag, np.round(yb, 3), "fine paper-P", round(float(sp), 3), "count256", round(float(sh), 3), "mdot_err", round(dg["mdot_error"], 3), flush=True)
    json.dump(out, open(S + "/family_theta5_fine.json", "w"))
