"""Structured, algebraic, differentiable mesh for axisymmetric finite volumes.

Mesh construction
-----------------
Grid lines of constant i are vertical (z = z_i). Along each one, the radial
nodes are placed with a wall-clustering map s(eta):

    z_ij = z_i,     r_ij = R_w(z_i) * s(eta_j),     eta_j = j / N_r

Every node is therefore a closed-form function of the wall radii R_w(z_i), so
`jax.grad` gives mesh sensitivities for free. No mesh-deformation solver is needed.

Index conventions
-----------------
* Cells:   (N_z, N_r).    Cell (i, j) has corner nodes (i,j), (i+1,j), (i+1,j+1), (i,j+1).
* i-faces: (N_z+1, N_r).  i-face (i, j) joins nodes (i,j) and (i,j+1); its normal points to +z.
* j-faces: (N_z, N_r+1).  j-face (i, j) joins nodes (i,j) and (i+1,j); its normal points to +r.
  j = 0 is the axis, j = N_r is the wall.
* Vectors are stored with a last axis of length 2 holding the (z, r) components.

Axisymmetric finite-volume metrics (everything is "per radian" of azimuth)
--------------------------------------------------------------------------
* Cell volume:     V = ∫∫ r dA. This is exact for straight-edged cells, using two triangles
                   with V_tri = A_tri * (r_a + r_b + r_c) / 3.
* Face vector:     S = n * L * r_mid. Here n is the unit normal in the (z, r) plane, L the
                   edge length and r_mid the edge-midpoint radius; ∫ r dl = L * r_mid is
                   exact for a straight edge. A flux F through the face is F · S.
* Planar vectors:  S_planar = n * L (no r weighting), used for planar gradients.

Divergence-theorem identity (tested in tests/test_mesh.py)
----------------------------------------------------------
For every cell, the outward face vectors satisfy

    Σ_faces S = ∮ r n dl = ∫∫ ∇r dA = (0, A),

where A is the planar cell area. This is why the radial-momentum equation carries the
source term p * A: it makes a uniform pressure field give exactly zero residual.
"""

from typing import NamedTuple

import jax.numpy as jnp


class Mesh(NamedTuple):
    node: jnp.ndarray          # (Nz+1, Nr+1, 2) node coordinates (z, r)
    cell_center: jnp.ndarray   # (Nz, Nr, 2) planar centroids
    area: jnp.ndarray          # (Nz, Nr) planar cell area A
    volume: jnp.ndarray        # (Nz, Nr) volume per radian V = ∫∫ r dA
    S_i: jnp.ndarray           # (Nz+1, Nr, 2) r-weighted face vectors on i-faces (+z)
    S_j: jnp.ndarray           # (Nz, Nr+1, 2) r-weighted face vectors on j-faces (+r)
    S_i_planar: jnp.ndarray    # (Nz+1, Nr, 2) planar face vectors n*L on i-faces
    S_j_planar: jnp.ndarray    # (Nz, Nr+1, 2) planar face vectors n*L on j-faces
    face_center_i: jnp.ndarray  # (Nz+1, Nr, 2) edge midpoints
    face_center_j: jnp.ndarray  # (Nz, Nr+1, 2) edge midpoints

    @property
    def shape(self):
        """Number of cells (N_z, N_r)."""
        return self.area.shape


def wall_clustering(eta, beta):
    """Radial node map s(eta) = tanh(beta * eta) / tanh(beta).

    s(0) = 0 (axis) and s(1) = 1 (wall). The slope ds/deta ∝ sech^2(beta*eta)
    is smallest at eta = 1, so cells are thinnest at the wall. Larger beta packs
    more nodes against the wall; beta -> 0 gives uniform spacing. beta must be > 0.
    """
    return jnp.tanh(beta * eta) / jnp.tanh(beta)


def _cross(a, b):
    """z-r 'cross product' a_z b_r - a_r b_z (twice the signed triangle area)."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _triangle_metrics(pa, pb, pc):
    """Planar area, volume per radian and centroid of triangle (pa, pb, pc), counter-clockwise."""
    area = 0.5 * _cross(pb - pa, pc - pa)
    volume = area * (pa[..., 1] + pb[..., 1] + pc[..., 1]) / 3.0
    centroid = (pa + pb + pc) / 3.0
    return area, volume, centroid


def make_mesh(z_nodes, R_wall, n_radial, beta=2.0):
    """Build the mesh from axial node positions and the wall radius at those nodes.

    Arguments
    ---------
    z_nodes  : (Nz+1,) increasing axial node positions
    R_wall   : (Nz+1,) wall radius R_w(z_i) at each axial node
    n_radial : number of cells N_r between axis and wall
    beta     : wall-clustering strength (see `wall_clustering`)
    """
    eta = jnp.linspace(0.0, 1.0, n_radial + 1)
    s = wall_clustering(eta, beta)

    Z = jnp.broadcast_to(z_nodes[:, None], (z_nodes.shape[0], n_radial + 1))
    R = R_wall[:, None] * s[None, :]
    node = jnp.stack([Z, R], axis=-1)

    # --- cells: split each quad (a, b, c, d) into triangles (a, b, c) and (a, c, d)
    a = node[:-1, :-1]   # (i,   j)
    b = node[1:, :-1]    # (i+1, j)
    c = node[1:, 1:]     # (i+1, j+1)
    d = node[:-1, 1:]    # (i,   j+1)
    A1, V1, C1 = _triangle_metrics(a, b, c)
    A2, V2, C2 = _triangle_metrics(a, c, d)
    area = A1 + A2
    volume = V1 + V2
    cell_center = (A1[..., None] * C1 + A2[..., None] * C2) / area[..., None]

    # --- i-faces: edge from (i, j) to (i, j+1); normal (dr, -dz) points to +z
    t_i = node[:, 1:] - node[:, :-1]
    S_i_planar = jnp.stack([t_i[..., 1], -t_i[..., 0]], axis=-1)
    face_center_i = 0.5 * (node[:, 1:] + node[:, :-1])
    S_i = S_i_planar * face_center_i[..., 1:2]

    # --- j-faces: edge from (i, j) to (i+1, j); normal (-dr, dz) points to +r
    t_j = node[1:, :] - node[:-1, :]
    S_j_planar = jnp.stack([-t_j[..., 1], t_j[..., 0]], axis=-1)
    face_center_j = 0.5 * (node[1:, :] + node[:-1, :])
    S_j = S_j_planar * face_center_j[..., 1:2]

    return Mesh(node, cell_center, area, volume, S_i, S_j,
                S_i_planar, S_j_planar, face_center_i, face_center_j)


def outward_face_sum(mesh: Mesh, weighted=True):
    """Σ over the four faces of each cell of the outward face vectors, shape (Nz, Nr, 2).

    With weighted=True this should equal (0, A) per cell; with weighted=False it
    should equal (0, 0) (a closed polygon).
    """
    S_i = mesh.S_i if weighted else mesh.S_i_planar
    S_j = mesh.S_j if weighted else mesh.S_j_planar
    return S_i[1:] - S_i[:-1] + S_j[:, 1:] - S_j[:, :-1]
