"""Ideal-gas model and the non-dimensionalization used by the solver.

Non-dimensionalization
----------------------
Pick a reference length L_ref, density rho_ref and temperature T_ref. Then

    U_ref = sqrt(R_gas * T_ref),     p_ref = rho_ref * U_ref**2 = rho_ref * R_gas * T_ref.

In these units the gas constant is 1, so

    p = rho * T,    e = T / (gamma - 1),    h = gamma/(gamma - 1) * T,    c**2 = gamma * T.

The non-dimensional viscosity at T = 1 is mu_ref = mu(T_ref) / (rho_ref U_ref L_ref) = 1 / Re_ref.

Unknowns
--------
The solver works with primitive variables per cell, q = (p', u, v, T), where p' = p - p_offset
is a gauge pressure (`FlowParams.p_offset` is a constant, usually the outlet pressure). Using
p' instead of p avoids losing digits when the pressure changes are tiny compared with p.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

# Indices into the last axis of q
P, U, V, T = 0, 1, 2, 3
N_VAR = 4

SUTHERLAND_AIR_K = 110.4   # Sutherland constant for air [K]


class FlowParams(NamedTuple):
    """Physical parameters, non-dimensional. Plain Python numbers (they are compile-time constants)."""
    gamma: float = 1.4
    Pr: float = 0.71
    mu_ref: float = 1e-3        # viscosity at T = 1, i.e. 1 / Re_ref
    sutherland_S: float = 0.0   # Sutherland constant / T_ref; 0 means constant viscosity
    p_offset: float = 1.0       # p = p_offset + p'


class Reference(NamedTuple):
    """Dimensional reference state (SI) for converting to/from non-dimensional values."""
    length: float               # [m]
    density: float              # [kg/m^3]
    temperature: float          # [K]
    R_gas: float = 287.05       # [J/(kg K)]

    @property
    def velocity(self):
        return (self.R_gas * self.temperature) ** 0.5

    @property
    def pressure(self):
        return self.density * self.R_gas * self.temperature


def pressure(q, flow: FlowParams):
    """Absolute pressure p = p_offset + p'."""
    return flow.p_offset + q[..., P]


def density(q, flow: FlowParams):
    """Ideal gas: rho = p / T."""
    return pressure(q, flow) / q[..., T]


def sound_speed(q, flow: FlowParams):
    """c = sqrt(gamma * T)."""
    return jnp.sqrt(flow.gamma * q[..., T])


def total_enthalpy(q, flow: FlowParams):
    """H = gamma/(gamma-1) * T + (u^2 + v^2)/2."""
    return flow.gamma / (flow.gamma - 1.0) * q[..., T] + 0.5 * (q[..., U] ** 2 + q[..., V] ** 2)


def viscosity(T_, flow: FlowParams):
    """Sutherland's law mu = mu_ref * T^{3/2} (1 + S) / (T + S); constant mu_ref when S = 0."""
    if flow.sutherland_S == 0.0:
        return flow.mu_ref * jnp.ones_like(T_)
    S = flow.sutherland_S
    return flow.mu_ref * T_ ** 1.5 * (1.0 + S) / (T_ + S)


def conductivity(mu, flow: FlowParams):
    """Fourier conductivity k = mu * c_p / Pr, with c_p = gamma / (gamma - 1)."""
    return mu * flow.gamma / ((flow.gamma - 1.0) * flow.Pr)


def conservative(q, flow: FlowParams):
    """Conservative variables (rho, rho u, rho v, rho E) from primitive q = (p', u, v, T)."""
    rho = density(q, flow)
    E = q[..., T] / (flow.gamma - 1.0) + 0.5 * (q[..., U] ** 2 + q[..., V] ** 2)
    return jnp.stack([rho, rho * q[..., U], rho * q[..., V], rho * E], axis=-1)


def conservative_jacobian(q, flow: FlowParams):
    """M = dU/dq for every cell, shape (..., 4, 4). Used by the pseudo-time term of Newton."""
    one_cell = jax.jacfwd(lambda qc: conservative(qc, flow))
    flat = q.reshape(-1, N_VAR)
    return jax.vmap(one_cell)(flat).reshape(q.shape + (N_VAR,))
