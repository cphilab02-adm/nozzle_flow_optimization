"""The steady residual R(q) of the axisymmetric compressible Navier-Stokes equations.

For every cell (per radian of azimuth):

    R = Σ_faces (F_conv - F_visc)·S  -  (0, 0, (p' - τ_θθ) A, 0)

where S is the r-weighted outward face vector and A the planar cell area. The steady
solution satisfies R(q) = 0. Every derivative we need (Newton Jacobian, adjoint, shape
sensitivities) is an exact JAX derivative of this one function.
"""

import jax.numpy as jnp

from .boundary import (BoundaryData, pad_axial, pad_radial,
                       padded_centers_axial, padded_centers_radial)
from .fluxes import roe_flux_low_mach, stress_tensor, viscous_flux
from .gas import P, U, V, T, FlowParams, viscosity
from .mesh import Mesh
from .reconstruct import muscl_faces


def unit_and_length(S):
    """Split face vectors S (..., 2) into unit normals and lengths."""
    length = jnp.sqrt(jnp.sum(S * S, axis=-1))
    return S / length[..., None], length


def cell_gradients(Qi, Qj, mesh: Mesh):
    """Planar Green-Gauss gradients ∇φ ≈ (1/A) Σ_faces φ_f S_planar, shape (N_z, N_r, 4, 2).

    Face values are the average of the two neighbouring cells (ghosts at boundaries).
    """
    phi_i = 0.5 * (Qi[1:-2] + Qi[2:-1])             # (N_z+1, N_r, 4)
    phi_j = 0.5 * (Qj[:, 1:-2] + Qj[:, 2:-1])       # (N_z, N_r+1, 4)
    flux_i = phi_i[..., :, None] * mesh.S_i_planar[..., None, :]
    flux_j = phi_j[..., :, None] * mesh.S_j_planar[..., None, :]
    total = flux_i[1:] - flux_i[:-1] + flux_j[:, 1:] - flux_j[:, :-1]
    return total / mesh.area[..., None, None]


def face_gradient(phi_L, phi_R, grad_L, grad_R, x_L, x_R):
    """Face gradient: average of cell gradients, with its component along d = x_R - x_L
    replaced by the compact difference (φ_R - φ_L)/|d| (the non-orthogonal correction).
    """
    d = x_R - x_L
    d_len = jnp.sqrt(jnp.sum(d * d, axis=-1))
    d_hat = (d / d_len[..., None])[..., None, :]            # (..., 1, 2)
    g_avg = 0.5 * (grad_L + grad_R)                         # (..., 4, 2)
    along = (phi_R - phi_L) / d_len[..., None]              # (..., 4)
    correction = along - jnp.sum(g_avg * d_hat, axis=-1)    # (..., 4)
    return g_avg + correction[..., None] * d_hat


def residual(q, mesh: Mesh, bc: BoundaryData, flow: FlowParams, scheme="kappa"):
    """Steady residual R(q), shape (N_z, N_r, 4). q holds primitive (p', u, v, T) per cell."""
    Qi = pad_axial(q, bc, flow.p_offset)       # (N_z+4, N_r, 4)
    Qj = pad_radial(q)          # (N_z, N_r+4, 4)

    # --- convective fluxes (low-Mach Roe on MUSCL face states)
    n_i, len_i = unit_and_length(mesh.S_i_planar)
    n_j, len_j = unit_and_length(mesh.S_j_planar)
    area_i = len_i * mesh.face_center_i[..., 1]             # |S| = L * r_face
    area_j = len_j * mesh.face_center_j[..., 1]
    qL, qR = muscl_faces(Qi, axis=0, scheme=scheme)
    F_i = roe_flux_low_mach(qL, qR, n_i, flow) * area_i[..., None]
    qL, qR = muscl_faces(Qj, axis=1, scheme=scheme)
    F_j = roe_flux_low_mach(qL, qR, n_j, flow) * area_j[..., None]

    # --- viscous fluxes
    grad = cell_gradients(Qi, Qj, mesh)
    G_i = jnp.concatenate([grad[:1], grad, grad[-1:]], axis=0)        # ghost gradients = copies
    G_j = jnp.concatenate([grad[:, :1], grad, grad[:, -1:]], axis=1)
    C_i = padded_centers_axial(mesh)
    C_j = padded_centers_radial(mesh)

    phiL, phiR = Qi[1:-2], Qi[2:-1]
    g_face = face_gradient(phiL, phiR, G_i[:-1], G_i[1:], C_i[:-1], C_i[1:])
    F_i = F_i - viscous_flux(0.5 * (phiL + phiR), g_face, mesh.face_center_i[..., 1], mesh.S_i, flow)

    phiL, phiR = Qj[:, 1:-2], Qj[:, 2:-1]
    g_face = face_gradient(phiL, phiR, G_j[:, :-1], G_j[:, 1:], C_j[:, :-1], C_j[:, 1:])
    F_j = F_j - viscous_flux(0.5 * (phiL + phiR), g_face, mesh.face_center_j[..., 1], mesh.S_j, flow)

    # --- assemble: net outward flux minus source
    R = (F_i[1:] - F_i[:-1]) + (F_j[:, 1:] - F_j[:, :-1])
    mu_c = viscosity(q[..., T], flow)
    tau_tt = stress_tensor(grad, q[..., V], mesh.cell_center[..., 1], mu_c)[3]
    source_r = (q[..., P] - tau_tt) * mesh.area
    return R.at[..., V].add(-source_r)


def spectral_radius(q, mesh: Mesh, flow: FlowParams):
    """Per-cell sum of wave speeds × face areas, used for the local pseudo-time step.

        λ = Σ_faces (|u·n| + c) |S|  +  ν_eff (Σ_faces |S|)^2 / V,   ν_eff = max(4/3, γ/Pr) μ/ρ
    """
    _, len_i = unit_and_length(mesh.S_i)
    _, len_j = unit_and_length(mesh.S_j)
    c = jnp.sqrt(flow.gamma * q[..., T])
    speed = jnp.sqrt(q[..., U] ** 2 + q[..., V] ** 2)
    face_sum = len_i[1:] + len_i[:-1] + len_j[:, 1:] + len_j[:, :-1]
    rho = (flow.p_offset + q[..., P]) / q[..., T]
    nu = max(4.0 / 3.0, flow.gamma / flow.Pr) * viscosity(q[..., T], flow) / rho
    return (speed + c) * face_sum + nu * face_sum ** 2 / mesh.volume
