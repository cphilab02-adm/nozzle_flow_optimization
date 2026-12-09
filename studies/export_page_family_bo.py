"""Export for the results page: (1) the gradient polish of the best Bayesian-optimization design (θ ≥ 5°), with wall,
Mach field and trajectories at every distinct design; (2) the search summary: every BO evaluation and the table of runs.

Usage: python studies/export_page_family_bo.py DATA_DIR      (after all optimize_family_*.py and verify_family_*.py)
Reads  family_bo_theta{20,5}_polish.json, family_bo_theta5_search.json, family_bo_theta5_polish0_states.npy,
       family_gradient_theta5.json, family_gradient_theta{20,5}_best_design.npy,
       family_gradient_theta20_fine.json, family_bo_theta20_fine.json, family_theta5_fine.json
Writes page/family_bo_theta5.json, page/family_search.json"""
import sys, json, base64, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import os; PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page")
from nozzle_opt.nozzle import *
from nozzle_opt.gas import P, T, U, V
from page_trajectories import traj_record
S = sys.argv[1]; st = NozzleSetup(); mm = R_N * 1e3; sc = np.array([1.0, 5e-3 / R_N, np.pi / 9])
# ---- gradient polish of the best BO design (theta >= 5 deg) ----
G = json.load(open(S + "/family_bo_theta5_polish.json"))[0]; L = G["log"]; Q = np.load(S + "/family_bo_theta5_polish0_states.npy"); assert len(L) == len(Q)
recs = []; prev = None; best = np.inf
for r, q in zip(L, Q):
    y = np.array(r["y"])
    if prev is not None and np.abs(y - prev).max() < 1e-9: continue
    prev = y; x = jnp.asarray(y * sc); acc = r["J"] < best - 1e-12; best = min(best, r["J"])
    z = np.asarray(axial_nodes(x, st)); R = np.asarray(wall_radius(jnp.asarray(z), x))
    mach = np.sqrt(q[..., U]**2 + q[..., V]**2) / np.sqrt(FLOW.gamma * q[..., T]); kap = float(mid_diameter_ratio(x)); R_in = float(R[0])
    recs.append(dict(best=bool(acc), beta=round(float(y[0]), 4), kappa=round(kap, 4), dc=round(2 * mm * (1 + kap * (R_in - 1)), 4), din=round(2 * mm * R_in, 4),
                     L_in=round(float(y[1]) * 5, 4), theta=round(float(y[2]) * 20, 3), score=round(r["score"], 4), score_count=round(r["score_count"], 4),
                     P=np.round(r["P"], 4).tolist(), mdot_err=round(r["mdot_error"], 4), p_in=round(r["p_inlet_kPa"], 2), mach_exit=round(r["mach_exit_axis"], 4),
                     zn=np.round(z * mm, 4).tolist(), rw=np.round(R * mm, 4).tolist(),
                     m=base64.b64encode(np.clip(np.round(mach * 255), 0, 255).astype(np.uint8).tobytes()).decode(),
                     traj=[dict(d_um=t["d_um"], lines=[dict(z=np.round(l["z"], 3).tolist(), r=np.round(np.abs(l["r"]), 3).tolist(), f=(2 if l["dep"] else (0 if l["foc"] else 1))) for l in t["lines"]])
                           for t in traj_record(q, x, st, n_lines=24, keep=56)]))
    print(len(recs), recs[-1]["score"], flush=True)
ib = int(np.argmax([r["score"] for r in recs]))
with open(PAGE + "/family_bo_theta5.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in [dict(n_evals=len(L), i_best=ib)] + recs) + "\n]\n")
# ---- search summary: every BO evaluation, and the table of runs ----
B = json.load(open(S + "/family_bo_theta5_search.json")); V = json.load(open(S + "/family_gradient_theta20_fine.json")); V1 = json.load(open(S + "/family_bo_theta20_fine.json")); V2 = json.load(open(S + "/family_theta5_fine.json"))
G1 = json.load(open(S + "/family_bo_theta20_polish.json")); D2 = json.load(open(S + "/family_gradient_theta5.json")); G2 = json.load(open(S + "/family_bo_theta5_polish.json"))
pts = []; bo_i = 0
for i, r in enumerate(B):
    if not r["ok"]: continue
    y = r["y"]; stage = "known" if i < 4 else ("space" if (i < 20 or r["tag"] == "init") else "bo"); low = i >= 60
    pts.append(dict(n=len(pts) + 1, stage=stage, low=low, beta=round(y[0], 4), kappa=round(r["kappa"], 4), L_in=round(y[1] * 5, 3), theta=round(y[2] * 20, 2), score=round(r["score"], 4), mdot_err=round(r["mdot_error"], 4)))
def design(y, kap): return dict(L_in=round(y[1] * 5, 2), theta=round(y[2] * 20, 1), kappa=round(kap, 3))
kap = lambda y: float(mid_diameter_ratio(jnp.asarray(np.array(y) * sc)))
b1 = G1[0]; v1 = V1[str(np.round(b1["y"], 4).tolist())]; yD = np.load(S + "/family_gradient_theta20_best_design.npy").tolist(); yL = np.load(S + "/family_gradient_theta5_best_design.npy").tolist()
runs = [dict(name="Case 10 (start; the paper's best)", **design([0, 1, 1], 0.5), work=V["case10_work"]["score"], fine=V["case10_fine"]["score"], cost="—"),
        dict(name="Gradient only, θ ≥ 20°", **design(yD, kap(yD)), work=V["opt_work"]["score"], fine=V["opt_fine"]["score"], cost="125 evaluations"),
        dict(name="BO then gradient, θ ≥ 20°", **design(b1["y"], kap(b1["y"])), work=b1["score"], fine=v1["fine"], cost=f"56 BO solves + {sum(len(g['log']) for g in G1)} gradient evaluations (3 starts)"),
        dict(name="Gradient only, θ ≥ 5°", **design(yL, kap(yL)), work=max(r["score"] for r in D2), fine=V2["grad_low"]["score"], cost=f"{len(D2)} evaluations"),
        dict(name="BO then gradient, θ ≥ 5°", **design(G2[0]["y"], kap(G2[0]["y"])), work=G2[0]["score"], fine=V2["bo_low"]["score"], cost=f"52 more BO solves + {sum(len(g['log']) for g in G2)} gradient evaluations (3 starts)")]
with open(PAGE + "/family_search.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in [dict(runs=runs, best_fine=dict(V2["bo_low"], P=np.round(V2["bo_low"]["P"], 4).tolist()))] + pts) + "\n]\n")
for r in runs: print(json.dumps(r))
print("points", len(pts), "run2 records", len(recs), "of", len(L), "best", ib)
