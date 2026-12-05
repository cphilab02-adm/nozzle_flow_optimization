s = open("run_BO.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("S = sys.argv[1]; N_INIT, N_BO = int(sys.argv[2]), int(sys.argv[3])", "S = sys.argv[1]; N_INIT, N_BO = int(sys.argv[2]), int(sys.argv[3]); TH_LO = float(sys.argv[4]); TAG = sys.argv[5]")
rep("LO = np.array([-1.0, 1e-3 / R_N / L_REF, 1.0])", "LO = np.array([-1.0, 1e-3 / R_N / L_REF, np.deg2rad(TH_LO) / THETA_REF])")
rep('open(S + "/BO_results.json", "w")', 'open(S + f"/BO{TAG}_results.json", "w")')
# seed with the earlier BO archive (flows + scores) instead of the four known designs
a = s.index("# ---- known designs"); b = s.index("# ---- initial space-filling designs")
s = s[:a] + '''# ---- earlier evaluations (theta >= 20 deg): reuse their flows for warm starts and their Scores for the GP ----
prev = [r for r in json.load(open(S + "/BO_results.json")) if r["ok"]]; AY = np.load(S + "/BO_arch_y.npy"); AQ = np.load(S + "/BO_arch_q.npy")
for r in prev:
    k = int(np.argmin(np.abs(AY - np.array(r["y"])).max(axis=1))); assert np.abs(AY[k] - np.array(r["y"])).max() < 1e-9
    arch_y.append(AY[k]); arch_q.append(AQ[k]); log.append(dict(r, tag="prev"))
print("reused", len(log), "earlier designs", flush=True)
''' + s[b:]
# new space-filling points only in the newly opened region theta < 20 deg
rep("pts = LO + qmc.Sobol(3, seed=1).random(N_INIT) * (HI - LO)", "pts = LO + qmc.Sobol(3, seed=2).random(N_INIT) * (np.array([HI[0], HI[1], 1.0]) - LO)")
for f in ("BO_grad.json", ):
    rep(f'open(S + "/{f}", "w")', f'open(S + f"/BO{{TAG}}_grad.json", "w")')
rep('np.save(S + f"/BO_grad{si}_q.npy", np.array(Q)); np.save(S + f"/BO_grad{si}_qbest.npy", bst["q"])', 'np.save(S + f"/BO{TAG}_grad{si}_q.npy", np.array(Q)); np.save(S + f"/BO{TAG}_grad{si}_qbest.npy", bst["q"])')
rep('np.save(S + "/BO_arch_y.npy", np.array(arch_y)); np.save(S + "/BO_arch_q.npy", np.array(arch_q))', 'np.save(S + f"/BO{TAG}_arch_y.npy", np.array(arch_y)); np.save(S + f"/BO{TAG}_arch_q.npy", np.array(arch_q))')
open("run_BO2.py", "w", encoding="utf-8").write(s); print("ok")
