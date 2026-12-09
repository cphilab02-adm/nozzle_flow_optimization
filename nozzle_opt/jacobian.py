"""Exact sparse Jacobian dR/dq from a handful of batched forward-mode derivatives (graph colouring).

Idea
----
The residual of cell (i, j) only depends on cells (i+di, j+dj) with |di| + |dj| <= 2
(MUSCL needs two neighbours along each grid line; the viscous terms need diagonal
neighbours). Give cell (i, j) the colour (i mod 5) + 5 (j mod 5). Two cells with the same
colour are at least 5 cells apart in i or in j, so they never appear in the same residual
stencil. Perturbing all cells of one colour at once (one `jvp`) therefore gives, for every
residual, the derivative with respect to exactly one cell of that colour. Each colour is
seeded once per variable, so 25 colours × 4 variables = 100 jvps give the whole Jacobian,
exactly, at any mesh size.

`tests/test_jacobian.py` checks the assembled matrix against direct JAX jvps.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

STENCIL = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if abs(di) + abs(dj) <= 2]
N_COLORS = 25


class Coloring(NamedTuple):
    seeds: jnp.ndarray     # (N_COLORS * n_var, N_z, N_r, n_var) seed directions
    gather: np.ndarray     # flat indices into the stacked jvp outputs, one per nonzero
    rows: np.ndarray       # row index of each nonzero
    cols: np.ndarray       # column index of each nonzero
    size: int              # N_z * N_r * n_var


def cell_color(i, j):
    return (i % 5) + 5 * (j % 5)


def build_coloring(nz, nr, n_var=4):
    """Precompute the seeds and the sparsity pattern for an (nz, nr) mesh."""
    I, J = np.meshgrid(np.arange(nz), np.arange(nr), indexing="ij")
    color = cell_color(I, J)

    seeds = np.zeros((N_COLORS * n_var, nz, nr, n_var))
    for c in range(N_COLORS):
        for k in range(n_var):
            seeds[c * n_var + k, :, :, k] = (color == c)

    def flat(i, j, m):
        return (i * nr + j) * n_var + m

    size = nz * nr * n_var
    rows, cols, gather = [], [], []
    for di, dj in STENCIL:
        Ii, Jj = I + di, J + dj
        ok = (Ii >= 0) & (Ii < nz) & (Jj >= 0) & (Jj < nr)
        i_out, j_out, i_in, j_in = I[ok], J[ok], Ii[ok], Jj[ok]
        for m in range(n_var):           # residual component (row)
            for k in range(n_var):       # unknown component (column)
                seed = cell_color(i_in, j_in) * n_var + k
                rows.append(flat(i_out, j_out, m))
                cols.append(flat(i_in, j_in, k))
                gather.append(seed * size + flat(i_out, j_out, m))
    return Coloring(jnp.asarray(seeds), np.concatenate(gather),
                    np.concatenate(rows), np.concatenate(cols), size)


def make_jacobian_fn(residual, coloring: Coloring):
    """Return a compiled function (q, *args) -> nonzero values of dR/dq (ordered like coloring.rows/cols).

    `residual(q, *args)`: extra arguments (e.g. shape parameters) are traced, not baked in,
    so changing them does not trigger recompilation.
    """
    gather = jnp.asarray(coloring.gather)

    @jax.jit
    def values(q, *args):
        def one_seed(seed):
            return jax.jvp(lambda x: residual(x, *args), (q,), (seed,))[1]
        out = jax.vmap(one_seed)(coloring.seeds)
        return out.reshape(-1)[gather]

    return values


def to_sparse(values, coloring: Coloring):
    """Assemble the nonzero values into a scipy CSC matrix."""
    return sp.csc_matrix((np.asarray(values), (coloring.rows, coloring.cols)),
                         shape=(coloring.size, coloring.size))
