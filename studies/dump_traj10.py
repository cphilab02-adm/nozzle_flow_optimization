import sys, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])
from nozzle_opt.nozzle import *
from trajlib import traj_record
S = sys.argv[1]; st = NozzleSetup()
x = jnp.array([0.0, 5e-3 / R_N, np.pi / 9])
T = traj_record(np.load(S + "/q_case10.npy"), x, st)
json.dump(T, open(S + "/traj_case10.json", "w"), separators=(",", ":"))
for t in T:
    L = t["lines"]; print(t["d_um"], "um: deposited", sum(l["dep"] for l in L), "focused", sum(l["foc"] for l in L), "of", len(L),
        "| crossings of axis:", sum(min(l["r"]) < 0 for l in L), "| points/line", len(L[0]["z"]), "| exit r of outermost non-dep:", [l["r"][-1] for l in L if not l["dep"]][-1])
