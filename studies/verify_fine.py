import sys, json, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import NozzleSetup, Solver, diagnostics, design_vector, R_N
from nozzle_opt.optimize import to_x
from nozzle_opt.particles import score_hard, log_spaced_diameters
S = sys.argv[1]
d = log_spaced_diameters(20)
out = {}
def scores(q, x, setup, tag):
    r = {}
    for n in (64, 256):
        s, P = score_hard(jnp.asarray(q), x, setup, d, n_seeds=n)
        r[f"score_{n}"] = float(s); r[f"P_{n}"] = np.asarray(P).tolist()
    r.update(diagnostics(q, x, setup))
    print(tag, {k: v for k, v in r.items() if not k.startswith("P_")}, flush=True)
    print("   P256", np.round(r["P_256"], 3).tolist(), flush=True)
    out[tag] = r
    json.dump(out, open(S + "/verify_fine.json", "w"))
work, fine = NozzleSetup(), NozzleSetup(n_conv=144, n_throat=96, nr=40)
x10 = design_vector()
y = np.load(S + "/y_opt_eps0.03.npy"); xo = to_x(y)
out["y_opt"] = y.tolist()
scores(np.load(S + "/q_case10.npy"), x10, work, "case10_work")
scores(np.load(S + "/q_opt_eps0.03.npy"), xo, work, "opt_work")
scores(np.load(S + "/q_case10_fine.npy"), x10, fine, "case10_fine")
t = time.time()
sol = Solver(fine)
q, lu, hist, ok = sol.solve_cold(xo, verbose=False)
print("fine solve ok", ok, time.time() - t, flush=True)
if ok:
    np.save(S + "/q_opt_fine.npy", q)
    scores(q, xo, fine, "opt_fine")
# independent cold solve on the working mesh (checks the warm-started state is not a different branch)
sw = Solver(work)
q, lu, hist, ok = sw.solve_cold(xo)
print("work cold ok", ok, flush=True)
if ok:
    print("max diff vs warm", float(np.abs(q - np.load(S + "/q_opt_eps0.03.npy")).max()), flush=True)
    scores(q, xo, work, "opt_work_cold")
print("DONE", flush=True)
