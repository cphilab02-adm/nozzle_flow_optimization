"""Phase 1 checks on the discretization itself: flux consistency, quiescent gas, exact Jacobian."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nozzle_opt  # noqa: F401
from nozzle_opt.boundary import BoundaryData
from nozzle_opt.cases import PipeSetup, initial_state, pipe_problem
from nozzle_opt.fluxes import physical_flux, roe_flux_low_mach
from nozzle_opt.gas import FlowParams, conservative, conservative_jacobian
from nozzle_opt.geometry import PAPER_CASE_10, cone_nozzle_wall, nozzle_axial_nodes
from nozzle_opt.jacobian import build_coloring, make_jacobian_fn, to_sparse
from nozzle_opt.mesh import make_mesh
from nozzle_opt.residual import residual

FLOW = FlowParams(mu_ref=4e-4, sutherland_S=110.4 / 300.0)


def cone_mesh_nondim(nz_conv=14, nz_throat=10, nr=10):
    """Case 10 cone, lengths scaled by the throat radius."""
    c = PAPER_CASE_10._replace(R_n=1.0, L_in=PAPER_CASE_10.L_in / PAPER_CASE_10.R_n,
                               L_n=PAPER_CASE_10.L_n / PAPER_CASE_10.R_n)
    z = nozzle_axial_nodes(c, nz_conv, nz_throat)
    return make_mesh(z, cone_nozzle_wall(z, *c), nr)


def random_state(shape, key=0):
    """A smooth-ish, physically valid random state (p', u, v, T)."""
    k = jax.random.split(jax.random.PRNGKey(key), 4)
    return jnp.stack([0.01 * jax.random.normal(k[0], shape),
                      0.05 + 0.02 * jax.random.normal(k[1], shape),
                      0.01 * jax.random.normal(k[2], shape),
                      1.0 + 0.05 * jax.random.normal(k[3], shape)], axis=-1)


def test_roe_flux_is_consistent():
    """F_Roe(q, q) = F(q): no dissipation when left and right states agree."""
    q = random_state((7,))
    n = jnp.stack([jnp.cos(jnp.arange(7.0)), jnp.sin(jnp.arange(7.0))], axis=-1)
    np.testing.assert_allclose(roe_flux_low_mach(q, q, n, FLOW), physical_flux(q, n, FLOW),
                               rtol=1e-13, atol=1e-15)


def test_conservative_jacobian_matches_autodiff():
    q = random_state((3,))
    M = conservative_jacobian(q[None], FLOW)[0]
    for c in range(3):
        np.testing.assert_allclose(M[c], jax.jacfwd(lambda x: conservative(x, FLOW))(q[c]), rtol=1e-14)


def test_gas_at_rest_in_cone_has_zero_residual():
    """Uniform pressure, zero velocity on a curved mesh: R = 0 to round-off.

    This exercises the axisymmetric identity Σ_faces S = (0, A) that balances p on the wall
    against the p·A source term.
    """
    mesh = make_mesh(*(lambda z: (z, cone_nozzle_wall(z, *PAPER_CASE_10)))(
        nozzle_axial_nodes(PAPER_CASE_10, 12, 8)), 8)
    nz, nr = mesh.shape
    bc = BoundaryData(jnp.zeros(nr), jnp.zeros(nr), jnp.ones(nr), 0.3)
    q = jnp.zeros((nz, nr, 4)).at[..., 0].set(0.3).at[..., 3].set(1.0)
    R = residual(q, mesh, bc, FLOW)
    scale = 0.3 * jnp.max(mesh.area)
    assert jnp.max(jnp.abs(R)) < 1e-13 * scale


@pytest.mark.parametrize("scheme", ["kappa", "van_albada"])
@pytest.mark.parametrize("which", ["pipe", "cone"])
def test_colored_jacobian_is_exact(scheme, which):
    """The colour-compressed sparse Jacobian equals JAX's own directional derivatives."""
    if which == "pipe":
        mesh, bc = pipe_problem(1.0, PipeSetup(nz=13, nr=9))
    else:
        mesh = cone_mesh_nondim()
        nr = mesh.shape[1]
        bc = BoundaryData(0.02 * jnp.ones(nr), jnp.zeros(nr), jnp.ones(nr), 0.0)
    q = random_state(mesh.shape + ())  # (nz, nr, 4)
    res = lambda x: residual(x, mesh, bc, FLOW, scheme)
    coloring = build_coloring(*mesh.shape)
    J = to_sparse(make_jacobian_fn(res, coloring)(q), coloring)
    for seed in range(3):
        v = np.asarray(random_state(mesh.shape, key=10 + seed))
        Jv_exact = np.asarray(jax.jvp(res, (q,), (jnp.asarray(v),))[1]).ravel()
        np.testing.assert_allclose(J @ v.ravel(), Jv_exact, rtol=1e-11,
                                   atol=1e-12 * np.max(np.abs(Jv_exact)))


def test_taylor_remainder_is_second_order():
    """R(q + h dq) - R(q) - h J dq = O(h^2)."""
    mesh, bc = pipe_problem(1.0, PipeSetup(nz=10, nr=6))
    q = random_state(mesh.shape)
    dq = random_state(mesh.shape, key=5) - random_state(mesh.shape, key=6)
    res = lambda x: residual(x, mesh, bc, FLOW)
    R0, Jdq = jax.jvp(res, (q,), (dq,))
    errs = [float(jnp.linalg.norm(res(q + h * dq) - R0 - h * Jdq)) for h in (1e-2, 5e-3)]
    assert np.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.1)


def test_initial_state_shape():
    mesh, bc = pipe_problem(1.0, PipeSetup(nz=6, nr=4))
    assert initial_state(mesh, bc).shape == (6, 4, 4)
