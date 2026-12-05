"""Bayesian optimization of the paper's Score over the arc family y = [β, L_in/5mm, θ/20°], then gradient polish
(L-BFGS-B with adjoint gradients) from the best BO designs."""
import json, sys, time, warnings
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
from nozzle_opt.optimize import Problem, L_REF, THETA_REF
warnings.filterwarnings("ignore")
S = sys.argv[1]; N_INIT, N_BO = int(sys.argv[2]), int(sys.argv[3])
setup = NozzleSetup(); sol = Solver(setup); d = log_spaced_diameters(20)
scale = np.array([1.0, L_REF, THETA_REF])
LO = np.array([-1.0, 1e-3 / R_N / L_REF, 1.0]); HI = np.array([1.0, 20e-3 / R_N / L_REF, np.deg2rad(58.0) / THETA_REF])
unit = lambda y: (np.asarray(y) - LO) / (HI - LO)
paper = jax.jit(lambda q, x: score_paper(q, x, setup, d)); hard = jax.jit(lambda q, x: score_hard(q, x, setup, d, 64))
arch_y, arch_q = [], []          # solved designs, for warm starts
def warm(x, q):
    for cfl0 in (1e6, 1e3, 50.0):
        qq, lu, h, ok = sol.solve(jnp.asarray(x), q, 1.0, cfl0=cfl0, max_iter=60)
        if ok: return qq
    return None
def reach(y):
    """Flow at design y by walking from the nearest solved design; None if it cannot be reached."""
    y = np.asarray(y, float); k = int(np.argmin([np.linalg.norm(unit(y) - unit(a)) for a in arch_y]))
    ya, q = arch_y[k], arch_q[k]; t, dt = 0.0, min(1.0, 0.08 / max(np.linalg.norm(unit(y) - unit(ya)), 1e-12)); fails = 0
    while t < 1.0 - 1e-12:
        tn = min(1.0, t + dt); qq = warm((ya + tn * (y - ya)) * scale, q)
        if qq is None:
            dt *= 0.5; fails += 1
            if fails > 5: return None
        else: q, t = qq, tn
    return q
def evaluate(y, tag):
    t0 = time.time(); q = reach(y)
    if q is None:
        rec = dict(tag=tag, y=list(map(float, y)), ok=False, seconds=time.time() - t0); print(f"{tag} FAILED y={np.round(y, 3)}", flush=True); return rec, None
    x = jnp.asarray(np.asarray(y) * scale); sp, Pp = paper(jnp.asarray(q), x); sh, _ = hard(jnp.asarray(q), x)
    arch_y.append(np.asarray(y, float)); arch_q.append(q)
    rec = dict(tag=tag, y=list(map(float, y)), ok=True, score=float(sp), score_count=float(sh), P=np.asarray(Pp).tolist(), kappa=float(mid_diameter_ratio(x)),
               seconds=time.time() - t0, **diagnostics(q, x, setup))
    print(f"{tag} Score={rec['score']:.3f} beta={y[0]:.3f} kappa={rec['kappa']:.3f} L_in={y[1]*5:.2f}mm theta={y[2]*20:.1f} mdot_err={rec['mdot_error']:.3f} M_exit={rec['mach_exit_axis']:.3f} {rec['seconds']:.0f}s", flush=True)
    return rec, q
log = []
def save(): json.dump(log, open(S + "/BO_results.json", "w"))
# ---- known designs: Case 10, cone angle family, previous gradient optimum ----
for yk, f in [([0, 1, 1], "q_case10.npy"), ([0, 1, 1.5], "q3_cone_th30.npy"), ([0, 1, 2.0], "q3_cone_th40.npy"), ([0, 1, 2.5], "q3_cone_th50.npy")]:
    arch_y.append(np.array(yk, float)); arch_q.append(np.load(S + "/" + f))
    x = jnp.asarray(arch_y[-1] * scale); sp, Pp = paper(jnp.asarray(arch_q[-1]), x); sh, _ = hard(jnp.asarray(arch_q[-1]), x)
    log.append(dict(tag="known", y=arch_y[-1].tolist(), ok=True, score=float(sp), score_count=float(sh), P=np.asarray(Pp).tolist(), kappa=float(mid_diameter_ratio(x)), seconds=0.0, **diagnostics(arch_q[-1], x, setup)))
    print("known", np.round(arch_y[-1], 3), round(float(sp), 3), flush=True)
# ---- initial space-filling designs (sorted so each is reached from a near neighbour) ----
pts = LO + qmc.Sobol(3, seed=1).random(N_INIT) * (HI - LO)
todo = list(pts)
while todo:
    k = int(np.argmin([min(np.linalg.norm(unit(p) - unit(a)) for a in arch_y) for p in todo])); p = todo.pop(k)
    rec, q = evaluate(p, "init"); log.append(rec); save()
# ---- Bayesian optimization: GP (Matern 5/2 + noise), expected improvement ----
rng = np.random.default_rng(0)
for it in range(N_BO):
    ok = [r for r in log if r["ok"]]; bad = [r for r in log if not r["ok"]]
    X = np.array([unit(r["y"]) for r in ok] + [unit(r["y"]) for r in bad]); worst = min(r["score"] for r in ok)
    Y = np.array([r["score"] for r in ok] + [worst] * len(bad))
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern([0.3, 0.3, 0.3], (0.03, 3.0), nu=2.5) + WhiteKernel(1e-3, (1e-5, 1e-1)), normalize_y=True, n_restarts_optimizer=4, random_state=it).fit(X, Y)
    best = Y.max(); xb = X[int(np.argmax(Y))]
    C = np.vstack([rng.random((20000, 3)), np.clip(xb + 0.08 * rng.standard_normal((6000, 3)), 0, 1)])
    mu, sd = gp.predict(C, return_std=True); zz = (mu - best - 0.01) / np.maximum(sd, 1e-9); ei = (mu - best - 0.01) * norm.cdf(zz) + sd * norm.pdf(zz)
    ei[np.min(np.linalg.norm(C[:, None, :] - X[None, :, :], axis=2), axis=1) < 0.02] = -1
    c = C[int(np.argmax(ei))]; y = LO + c * (HI - LO)
    rec, q = evaluate(y, f"bo{it + 1}"); rec["ei"] = float(ei.max()); rec["gp_mu"] = float(mu[int(np.argmax(ei))]); log.append(rec); save()
ok = sorted([r for r in log if r["ok"]], key=lambda r: -r["score"])
print("BO best:", [(round(r["score"], 3), np.round(r["y"], 3).tolist()) for r in ok[:5]], flush=True)
# ---- gradient polish from the best, mutually distant BO designs ----
starts = []
for r in ok:
    if all(np.linalg.norm(unit(r["y"]) - unit(s["y"])) > 0.15 for s in starts): starts.append(r)
    if len(starts) == 3: break
MOVE = np.array([0.15, 0.15, 0.08]); B = list(zip(LO, HI)); G = []
for si, s0 in enumerate(starts):
    pb = Problem(lambda q, x: -score_paper(q, x, setup, d)[0], sol, scale=scale); pb.cold_fallback = False
    y = np.array(s0["y"]); k = int(np.argmin([np.linalg.norm(y - a) for a in arch_y])); pb.q = arch_q[k].copy()
    bst = dict(J=np.inf); rnd = 0; Q = []
    def extra(q, x):
        sh, _ = hard(q, x); sp, Pp = paper(q, x); return dict(score_count=float(sh), score=float(sp), P=np.asarray(Pp).tolist(), kappa=float(mid_diameter_ratio(x)))
    def f(yy):
        J, g = pb.value_and_grad(yy, extra)
        if J < 1e2:
            r = pb.log[-1]; r["round"] = rnd; r["start"] = si; Q.append(pb.q.copy())
            if J < bst["J"]: bst.update(J=J, y=np.array(yy), q=pb.q.copy())
            print(f"grad start {si} eval {len(pb.log)} round {rnd} Score={-J:.4f} beta={yy[0]:.3f} L_in={yy[1]*5:.2f} theta={yy[2]*20:.2f} grad={np.round(g, 2)}", flush=True)
        else: pb.q = bst["q"].copy()
        return J, g
    f(y); stall = 0
    for rnd in range(1, 7):
        J0 = bst["J"]; bn = [(max(lo, v - m), min(hi, v + m)) for (lo, hi), v, m in zip(B, y, MOVE)]
        res = minimize(f, y, jac=True, method="L-BFGS-B", bounds=bn, options=dict(maxiter=6, ftol=1e-10, gtol=1e-8)); y = bst["y"]; pb.q = bst["q"].copy()
        print(f"  start {si} round {rnd}: {-J0:.4f} -> {-bst['J']:.4f}", flush=True)
        stall = stall + 1 if J0 - bst["J"] < 2e-3 else 0
        if stall >= 2: break
    G.append(dict(start=s0["y"], start_score=s0["score"], y=y.tolist(), score=float(-bst["J"]), log=pb.log))
    json.dump(G, open(S + "/BO_grad.json", "w")); np.save(S + f"/BO_grad{si}_q.npy", np.array(Q)); np.save(S + f"/BO_grad{si}_qbest.npy", bst["q"])
np.save(S + "/BO_arch_y.npy", np.array(arch_y)); np.save(S + "/BO_arch_q.npy", np.array(arch_q))
print("ALL DONE", [(round(g["start_score"], 3), round(g["score"], 3), np.round(g["y"], 3).tolist()) for g in G], flush=True)
