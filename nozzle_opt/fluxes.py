"""Face fluxes: low-Mach Roe (convective) and Navier-Stokes (viscous + heat).

All fluxes are returned per unit face area in the direction of a unit normal n = (n_z, n_r).
The residual multiplies them by the r-weighted face area |S| = r_face * L_face.

Convective flux in the momentum equations uses the gauge pressure p'. A uniform pressure
p_offset gives zero net force, because Σ_faces S = (0, A) is balanced exactly by the
source term p * A (see mesh.py). So the constant part can be dropped from both.
"""

import jax.numpy as jnp

from .gas import P, U, V, T, FlowParams, conductivity, pressure, total_enthalpy, viscosity


def smooth_abs(x, delta):
    """|x| smoothed near zero: sqrt(x^2 + delta^2). Keeps the flux differentiable (entropy fix)."""
    return jnp.sqrt(x * x + delta * delta)


def smooth_min_one(x, k=8.0):
    """≈ min(x, 1) for x ≥ 0, smooth: x / (1 + x^k)^(1/k)."""
    return x / (1.0 + x ** k) ** (1.0 / k)


def physical_flux(q, n, flow: FlowParams):
    """Inviscid flux F·n = (rho u_n, rho u u_n + p' n_z, rho v u_n + p' n_r, rho H u_n)."""
    p_abs = pressure(q, flow)
    rho = p_abs / q[..., T]
    u, v = q[..., U], q[..., V]
    un = u * n[..., 0] + v * n[..., 1]
    H = total_enthalpy(q, flow)
    p_gauge = q[..., P]
    return jnp.stack([rho * un,
                      rho * u * un + p_gauge * n[..., 0],
                      rho * v * un + p_gauge * n[..., 1],
                      rho * H * un], axis=-1)


def roe_flux_low_mach(qL, qR, n, flow: FlowParams):
    """Roe's approximate Riemann flux with Rieper's (2011) low-Mach fix.

        F = (F_L + F_R)/2 - 1/2 Σ_k |λ_k| α_k r_k

    Waves (with Roe-averaged ρ, u, v, H, c and u_n = u·n):
        λ1 = u_n - c :  α1 = (Δp - ρ c z Δu_n) / (2c^2),  r1 = (1, u - c n_z, v - c n_r, H - u_n c)
        λ2 = u_n     :  α2 = Δρ - Δp / c^2,               r2 = (1, u, v, (u^2+v^2)/2)
                        shear  ρ (0, Δu - Δu_n n_z, Δv - Δu_n n_r, u Δu + v Δv - u_n Δu_n)
        λ3 = u_n + c :  α3 = (Δp + ρ c z Δu_n) / (2c^2),  r3 = (1, u + c n_z, v + c n_r, H + u_n c)

    Low-Mach fix: z = min(M, 1) scales the velocity jump in the acoustic waves. Plain Roe
    (z = 1) over-damps that jump by a factor 1/M, which gives O(M) instead of O(M^2) pressure
    errors at low Mach. In this nozzle M ≈ 0.01 in the inlet and ≈ 0.9 at the throat.
    """
    g = flow.gamma
    pL, pR = pressure(qL, flow), pressure(qR, flow)
    rhoL, rhoR = pL / qL[..., T], pR / qR[..., T]
    uL, vL, uR, vR = qL[..., U], qL[..., V], qR[..., U], qR[..., V]
    HL, HR = total_enthalpy(qL, flow), total_enthalpy(qR, flow)
    nz, nr = n[..., 0], n[..., 1]

    # Roe averages
    sL, sR = jnp.sqrt(rhoL), jnp.sqrt(rhoR)
    rho = sL * sR
    u = (sL * uL + sR * uR) / (sL + sR)
    v = (sL * vL + sR * vR) / (sL + sR)
    H = (sL * HL + sR * HR) / (sL + sR)
    q2 = u * u + v * v
    c2 = (g - 1.0) * (H - 0.5 * q2)
    c = jnp.sqrt(c2)
    un = u * nz + v * nr

    # jumps (pressure jump = gauge jump)
    dp = qR[..., P] - qL[..., P]
    drho = rhoR - rhoL
    du, dv = uR - uL, vR - vL
    dun = du * nz + dv * nr

    # low-Mach scaling of the acoustic velocity jump
    mach = jnp.sqrt(q2 + 1e-30) / c
    z = smooth_min_one(mach)

    a1 = (dp - rho * c * z * dun) / (2.0 * c2)
    a2 = drho - dp / c2
    a3 = (dp + rho * c * z * dun) / (2.0 * c2)

    # smoothed wave speeds; delta scales with the local flow speed so low-Mach accuracy is kept
    delta = 0.1 * jnp.sqrt(q2 + 1e-30)
    l1 = smooth_abs(un - c, delta)
    l2 = smooth_abs(un, delta)
    l3 = smooth_abs(un + c, delta)

    ones = jnp.ones_like(rho)
    r1 = jnp.stack([ones, u - c * nz, v - c * nr, H - un * c], axis=-1)
    r2 = jnp.stack([ones, u, v, 0.5 * q2], axis=-1)
    r3 = jnp.stack([ones, u + c * nz, v + c * nr, H + un * c], axis=-1)
    shear = rho[..., None] * jnp.stack([0.0 * ones, du - dun * nz, dv - dun * nr,
                                        u * du + v * dv - un * dun], axis=-1)

    dissipation = ((l1 * a1)[..., None] * r1
                   + (l2 * a2)[..., None] * r2 + l2[..., None] * shear
                   + (l3 * a3)[..., None] * r3)
    central = 0.5 * (physical_flux(qL, n, flow) + physical_flux(qR, n, flow))
    return central - 0.5 * dissipation


def stress_tensor(grad, v, r, mu):
    """Axisymmetric viscous stresses from velocity gradients.

    grad[..., var, dir] holds d(var)/d(z or r). With div = du/dz + dv/dr + v/r:
        τ_zz = μ (2 du/dz - 2/3 div)      τ_rr = μ (2 dv/dr - 2/3 div)
        τ_zr = μ (du/dr + dv/dz)          τ_θθ = μ (2 v/r  - 2/3 div)
    On the axis (r = 0) v/r is replaced by 0; those faces have zero area anyway.
    """
    du_dz, du_dr = grad[..., U, 0], grad[..., U, 1]
    dv_dz, dv_dr = grad[..., V, 0], grad[..., V, 1]
    r_safe = jnp.where(r > 0.0, r, 1.0)
    v_over_r = jnp.where(r > 0.0, v / r_safe, 0.0)
    div = du_dz + dv_dr + v_over_r
    tau_zz = mu * (2.0 * du_dz - 2.0 / 3.0 * div)
    tau_rr = mu * (2.0 * dv_dr - 2.0 / 3.0 * div)
    tau_zr = mu * (du_dr + dv_dz)
    tau_tt = mu * (2.0 * v_over_r - 2.0 / 3.0 * div)
    return tau_zz, tau_rr, tau_zr, tau_tt


def viscous_flux(q_face, grad_face, r_face, S, flow: FlowParams):
    """Viscous + heat flux through a face with (r-weighted) face vector S = (S_z, S_r).

        momentum-z : τ_zz S_z + τ_zr S_r
        momentum-r : τ_zr S_z + τ_rr S_r
        energy     : (u τ_zz + v τ_zr + k dT/dz) S_z + (u τ_zr + v τ_rr + k dT/dr) S_r
    """
    u, v, T_ = q_face[..., U], q_face[..., V], q_face[..., T]
    mu = viscosity(T_, flow)
    k = conductivity(mu, flow)
    tau_zz, tau_rr, tau_zr, _ = stress_tensor(grad_face, v, r_face, mu)
    Sz, Sr = S[..., 0], S[..., 1]
    f_mz = tau_zz * Sz + tau_zr * Sr
    f_mr = tau_zr * Sz + tau_rr * Sr
    f_e = ((u * tau_zz + v * tau_zr + k * grad_face[..., T, 0]) * Sz
           + (u * tau_zr + v * tau_rr + k * grad_face[..., T, 1]) * Sr)
    return jnp.stack([jnp.zeros_like(f_mz), f_mz, f_mr, f_e], axis=-1)
