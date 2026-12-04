"""Phase 0 checks: the axisymmetric mesh metrics are exact and differentiable."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nozzle_opt  # noqa: F401  (enables float64)
from nozzle_opt.geometry import (PAPER_CASE_10, PAPER_CASE_34, cone_nozzle_wall,
                                 geometric_nodes, nozzle_axial_nodes, pipe_wall)
from nozzle_opt.mesh import make_mesh, outward_face_sum, wall_clustering


def pipe_mesh(radius=1.0, length=5.0, nz=20, nr=12, beta=2.0):
    z = geometric_nodes(0.0, length, nz)
    return make_mesh(z, pipe_wall(z, radius), nr, beta)


def cone_volume_exact(R_n, L_in, L_n, theta):
    """∫ R_w(z)^2 / 2 dz for a straight cone (frustum) plus a straight throat."""
    R_in = R_n + L_in * jnp.tan(theta)
    return L_in * (R_in**2 + R_in * R_n + R_n**2) / 6.0 + R_n**2 * L_n / 2.0


def cone_mesh(nozzle, nr=16):
    z = nozzle_axial_nodes(nozzle, n_converging=30, n_throat=20)
    return make_mesh(z, cone_nozzle_wall(z, *nozzle), nr)


# --- clustering ------------------------------------------------------------

def test_wall_clustering_endpoints_and_monotone():
    eta = jnp.linspace(0, 1, 41)
    s = wall_clustering(eta, 2.5)
    assert s[0] == pytest.approx(0.0, abs=1e-15)
    assert s[-1] == pytest.approx(1.0, abs=1e-15)
    ds = jnp.diff(s)
    assert jnp.all(ds > 0)
    assert ds[-1] < ds[0]            # cells are smallest at the wall


def test_geometric_nodes_ratio():
    z = geometric_nodes(0.0, 2.0, 10, size_ratio=0.1)
    h = jnp.diff(z)
    assert z[0] == 0.0 and z[-1] == pytest.approx(2.0)
    assert h[-1] / h[0] == pytest.approx(0.1)


# --- exact volumes ---------------------------------------------------------

def test_pipe_volume_and_area():
    R, L = 1.3, 4.0
    m = pipe_mesh(R, L)
    assert jnp.sum(m.volume) == pytest.approx(R**2 * L / 2, rel=1e-13)
    assert jnp.sum(m.area) == pytest.approx(R * L, rel=1e-13)
    assert jnp.all(m.volume > 0) and jnp.all(m.area > 0)


@pytest.mark.parametrize("nozzle", [PAPER_CASE_10, PAPER_CASE_34])
def test_cone_nozzle_volume(nozzle):
    m = cone_mesh(nozzle)
    assert jnp.sum(m.volume) == pytest.approx(float(cone_volume_exact(*nozzle)), rel=1e-12)
    assert jnp.all(m.volume > 0)


# --- divergence-theorem identities ------------------------------------------

@pytest.mark.parametrize("make", [lambda: pipe_mesh(), lambda: cone_mesh(PAPER_CASE_10)])
def test_face_vectors_close_each_cell(make):
    m = make()
    planar = outward_face_sum(m, weighted=False)
    weighted = outward_face_sum(m, weighted=True)
    scale_p = jnp.max(jnp.abs(m.S_i_planar))
    scale_w = jnp.max(jnp.abs(m.S_i))
    # closed polygon: Σ n L = 0
    np.testing.assert_allclose(planar, 0.0, atol=1e-13 * scale_p)
    # axisymmetric identity: Σ r n L = (0, A)
    np.testing.assert_allclose(weighted[..., 0], 0.0, atol=1e-13 * scale_w)
    np.testing.assert_allclose(weighted[..., 1], m.area, rtol=1e-11, atol=1e-13 * scale_w)


def test_axis_faces_have_zero_area():
    m = cone_mesh(PAPER_CASE_10)
    np.testing.assert_array_equal(m.S_j[:, 0], 0.0)


# --- differentiability --------------------------------------------------------

def test_grad_pipe_volume_wrt_radius():
    """d/dR (R^2 L / 2) = R L, through the whole mesh construction."""
    R, L = 0.7, 3.0

    def total_volume(radius):
        return jnp.sum(pipe_mesh(radius, L).volume)

    assert jax.grad(total_volume)(R) == pytest.approx(R * L, rel=1e-12)


def test_grad_cone_volume_wrt_half_angle():
    """Mesh sensitivity w.r.t. a shape parameter matches the analytic derivative."""
    nz = PAPER_CASE_10

    def total_volume(theta):
        z = nozzle_axial_nodes(nz, 30, 20)
        return jnp.sum(make_mesh(z, cone_nozzle_wall(z, nz.R_n, nz.L_in, nz.L_n, theta), 16).volume)

    exact = jax.grad(lambda t: cone_volume_exact(nz.R_n, nz.L_in, nz.L_n, t))(nz.half_angle)
    assert jax.grad(total_volume)(nz.half_angle) == pytest.approx(float(exact), rel=1e-12)
