import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; st = NozzleSetup(); sol = Solver(st); d = log_spaced_diameters(20)
hard = jax.jit(lambda q, x: score_hard(q, x, st, d, 256)); paper = jax.jit(lambda q, x: score_paper(q, x, st, d))
L = json.load(open(S + "/D_paper.json")); b = min(L, key=lambda r: r["J"])
print("best y", b["y"], "Score", -b["J"]); print("P best  ", np.round(b["P"], 3).tolist()); print("P case10", np.round(L[0]["P"], 3).tolist())
print("d_um", np.round(np.asarray(d) * 1e6, 2).tolist())
yb = np.array(b["y"]); q = np.load(S + "/D_paper_qbest.npy"); sc = np.array([1.0, 5e-3 / R_N, np.pi / 9]); out = []
for beta in np.concatenate([np.arange(0.126, 0.36, 0.02), ]):
    x = jnp.asarray(np.array([beta, yb[1], yb[2]]) * sc)
    for cfl0 in (1e6, 1e3, 50.0):
        qq, lu, h, ok = sol.solve(x, q, 1.0, cfl0=cfl0, max_iter=80)
        if ok: break
    if not ok: print("fail", beta); continue
    q = qq; sp, Pp = paper(jnp.asarray(q), x); sh, _ = hard(jnp.asarray(q), x)
    print(f"beta {beta:.3f} paper-P {float(sp):.3f} count256 {float(sh):.3f}  P[13:] {np.round(np.asarray(Pp)[13:], 2).tolist()} P[8:12] {np.round(np.asarray(Pp)[8:12], 2).tolist()}", flush=True)
q = np.load(S + "/D_paper_qbest.npy")
for beta in np.arange(0.106, -0.02, -0.02):
    x = jnp.asarray(np.array([beta, yb[1], yb[2]]) * sc)
    for cfl0 in (1e6, 1e3, 50.0):
        qq, lu, h, ok = sol.solve(x, q, 1.0, cfl0=cfl0, max_iter=80)
        if ok: break
    if not ok: print("fail", beta); continue
    q = qq; sp, Pp = paper(jnp.asarray(q), x); sh, _ = hard(jnp.asarray(q), x)
    print(f"beta {beta:.3f} paper-P {float(sp):.3f} count256 {float(sh):.3f}  P[13:] {np.round(np.asarray(Pp)[13:], 2).tolist()} P[8:12] {np.round(np.asarray(Pp)[8:12], 2).tolist()}", flush=True)
