import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; d = log_spaced_diameters(20); fine = NozzleSetup(n_conv=144, n_throat=96, nr=40); SF = Solver(fine)
sc = np.array([1.0, 5e-3 / R_N, np.pi / 9]); G = json.load(open(S + "/BO_grad.json"))
ya = np.load(S + "/D_paper_ybest.npy"); q = np.load(S + "/D_paper_qfine.npy"); out = {}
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
    json.dump(out, open(S + "/BO_verify.json", "w"))
