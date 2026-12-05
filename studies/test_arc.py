import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from nozzle_opt.nozzle import *
from nozzle_opt.particles import *
S = sys.argv[1]; st = NozzleSetup(); d = log_spaced_diameters(20)
L = 5e-3 / R_N; th = np.pi / 9
x10 = design_vector(); x3 = jnp.array([0.0, L, th])
z = axial_nodes(x10, st)
print("cone vs arc(beta=0) max diff", float(jnp.abs(wall_radius(z, x10) - wall_radius(z, x3)).max()))
for beta in (-1, -0.5, 0.5, 1.0):
    x = jnp.array([beta, L, th]); R = np.asarray(wall_radius(z, x)); zz = np.asarray(z)
    ang = np.degrees(np.arctan(-np.diff(R) / np.diff(zz)))[: st.n_conv]
    # circle check: three points -> radius, compare a 4th point
    print(f"beta {beta}: kappa {float(mid_diameter_ratio(x)):.3f} wall angle inlet {ang[0]:.1f} throat {ang[-1]:.1f} min {ang.min():.1f} max {ang.max():.1f} monotone {bool((np.diff(R) <= 1e-12).all())} R_end {R[st.n_conv]:.6f}")
print("d kappa/d beta at 0:", float(jax.grad(lambda b: mid_diameter_ratio(jnp.array([b, L, th])))(0.0)))
q = jnp.asarray(np.load(S + "/q_case10.npy"))
sh, Ph = score_hard(q, x3, st, d, 64); sp, Pp = score_paper(q, x3, st, d)
print("Case 10 counting Score", float(sh), "paper-P Score", float(sp))
print(" P count", np.round(np.asarray(Ph), 3).tolist()); print(" P r_f  ", np.round(np.asarray(Pp), 3).tolist())
# derivative of score_paper wrt theta: AD (frozen flow) vs finite difference
f = lambda xx: score_paper(q, xx, st, d)[0]
g = np.asarray(jax.grad(f)(x3)); h = np.array([1e-3, 1e-2, 1e-4])
fd = [(float(f(x3.at[i].add(h[i]))) - float(f(x3.at[i].add(-h[i])))) / (2 * h[i]) for i in range(3)]
print("dScore/dx (flow frozen) AD", g, "FD", fd)
