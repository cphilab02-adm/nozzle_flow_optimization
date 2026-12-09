"""Particle trajectories as polylines for the results page (used by the export_page_family_*.py scripts)."""
import numpy as np, jax, jax.numpy as jnp
from nozzle_opt.nozzle import R_N, wall_radius, axial_nodes
from nozzle_opt.particles import trajectories
MM = R_N * 1e3
def traj_record(q, x, st, diam_m=(0.1e-6, 1e-6, 10e-6), n_lines=32, keep=160):
    """Per diameter: list of polylines [[z_mm...],[r_mm...]] (|r|, cut at wall contact or exit), plus fate."""
    q, x = jnp.asarray(q), jnp.asarray(x); L_in = float(x[-2]); z_end = float(axial_nodes(x, st)[-1]); out = []
    for d in diam_m:
        r0, z, r, r_exit, margin = [np.asarray(a) for a in trajectories(q, x, st, d, n_lines)]
        lines = []
        for i in range(n_lines):
            zz = np.concatenate([[0.0], z[i]]); rr = np.concatenate([[r0[i]], r[i]])
            Rw = np.asarray(wall_radius(jnp.asarray(np.minimum(zz, z_end)), x))
            hit = np.nonzero(np.abs(rr) >= Rw)[0]; out_ = np.nonzero(zz >= z_end)[0]
            n = len(zz)
            if len(out_): n = out_[0] + 1
            dep = bool(len(hit) and hit[0] < n)
            if dep: n = hit[0] + 1
            zz, rr = zz[:n].copy(), rr[:n].copy()
            if not dep and len(out_):      # end exactly on the exit plane
                f = (z_end - zz[-2]) / (zz[-1] - zz[-2]); rr[-1] = rr[-2] + f * (rr[-1] - rr[-2]); zz[-1] = z_end
            idx = np.unique(np.concatenate([np.linspace(0, n - 1, min(n, keep)).round().astype(int), [n - 1]]))
            lines.append(dict(z=np.round((zz[idx] - L_in) * MM, 4).tolist(), r=np.round(rr[idx] * MM, 4).tolist(), dep=dep,
                              foc=bool((not dep) and abs(r_exit[i]) <= 0.1 ** 0.5)))
        out.append(dict(d_um=d * 1e6, lines=lines))
    return out
