"""Export the gradient-only run (θ ≥ 20°) for the results page: wall, Mach field and particle trajectories at every
distinct design, plus the sweep and the fine-mesh check.

Usage: python studies/export_page_family_gradient.py DATA_DIR
Reads  family_gradient_theta20.json, family_gradient_theta20_states.npy, family_gradient_theta20_fine.json, family_sweep.json
Writes page/family_gradient_theta20.json"""
import sys, json, base64, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import os; PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "page")
from nozzle_opt.nozzle import *
from nozzle_opt.gas import P, T, U, V
from nozzle_opt.mesh import wall_clustering
from nozzle_opt.particles import log_spaced_diameters
from page_trajectories import traj_record
S = sys.argv[1]; st = NozzleSetup(); mm = R_N * 1e3
sc = np.array([1.0, 5e-3 / R_N, np.pi / 9])
L = json.load(open(S + "/family_gradient_theta20.json")); Q = np.load(S + "/family_gradient_theta20_states.npy"); assert len(L) == len(Q)
Vf = json.load(open(S + "/family_gradient_theta20_fine.json")); sw = json.load(open(S + "/family_sweep.json"))
recs = []; prev = None; best = np.inf
for r, q in zip(L, Q):
    y = np.array(r["y"])
    if prev is not None and np.abs(y - prev).max() < 1e-9: continue
    prev = y; x = jnp.asarray(y * sc); acc = r["J"] < best - 1e-12; best = min(best, r["J"])
    z = np.asarray(axial_nodes(x, st)); R = np.asarray(wall_radius(jnp.asarray(z), x))
    mach = np.sqrt(q[..., U]**2 + q[..., V]**2) / np.sqrt(FLOW.gamma * q[..., T])
    kap = float(mid_diameter_ratio(x)); R_in = float(R[0])
    recs.append(dict(best=bool(acc), beta=round(float(y[0]), 4), kappa=round(kap, 4), dc=round(2 * mm * (1 + kap * (R_in - 1)), 4), din=round(2 * mm * R_in, 4),
                     L_in=round(float(y[1]) * 5, 4), theta=round(float(y[2]) * 20, 3), score=round(r["score"], 4), score_count=round(r["score_count"], 4),
                     P=np.round(r["P"], 4).tolist(), mdot_err=round(r["mdot_error"], 4), p_in=round(r["p_inlet_kPa"], 2), mach_exit=round(r["mach_exit_axis"], 4),
                     zn=np.round(z * mm, 4).tolist(), rw=np.round(R * mm, 4).tolist(),
                     m=base64.b64encode(np.clip(np.round(mach * 255), 0, 255).astype(np.uint8).tobytes()).decode(),
                     traj=[dict(d_um=t["d_um"], lines=[dict(z=np.round(l["z"], 3).tolist(), r=np.round(np.abs(l["r"]), 3).tolist(), f=(2 if l["dep"] else (0 if l["foc"] else 1))) for l in t["lines"]])
                           for t in traj_record(q, x, st, n_lines=24, keep=56)]))
    print(len(recs), recs[-1]["score"], flush=True)
ib = int(np.argmax([r["score"] for r in recs]))
meta = dict(nz=st.nz, nr=st.nr, L_n=2.0, r_throat=mm, r_focus=mm * 0.1 ** 0.5, n_evals=len(L), i_best=ib,
            s_nodes=np.round(np.asarray(wall_clustering(jnp.linspace(0, 1, st.nr + 1), st.beta)), 5).tolist(),
            d_um=np.round(np.asarray(log_spaced_diameters(20)) * 1e6, 4).tolist(),
            sweep=[dict(tag=s["tag"], beta=s["beta"], L_in=round(s["L_in_mm"], 3), theta=round(s["theta_deg"], 2), kappa=round(s["kappa"], 4), score=round(s["score_paper"], 4),
                        score_count=round(s["score_count"], 4), mdot_err=round(s["mdot_error"], 4)) for s in sw],
            verify={k: {kk: vv for kk, vv in v.items() if not kk.startswith("P")} | dict(P=np.round(v["P"], 4).tolist()) for k, v in Vf.items()})
with open(PAGE + "/family_gradient_theta20.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in [meta] + recs) + "\n]\n")
print("records", len(recs), "of", len(L), "best index", ib, recs[ib]["score"], "Lmax", max(r["L_in"] for r in recs), "rmax", max(r["rw"][0] for r in recs), "score min", min(r["score"] for r in recs))
