"""Ready-made problem set-ups (mesh + boundary data as functions of shape parameters)."""

from typing import NamedTuple

import jax.numpy as jnp

from .boundary import BoundaryData
from .gas import N_VAR, P, U, T, SUTHERLAND_AIR_K, FlowParams, Reference
from .geometry import (PAPER_CASE_10, ConeNozzle, cone_nozzle_wall, geometric_nodes,
                       nozzle_axial_nodes, pipe_wall)
from .mesh import make_mesh


class PipeSetup(NamedTuple):
    """Non-dimensional laminar pipe with a parabolic (fully developed) inlet profile."""
    length: float = 6.0
    volume_flow: float = 0.01 * jnp.pi   # Q; mean velocity is Q / (π R^2)
    nz: int = 48
    nr: int = 16
    beta: float = 1.5                    # wall clustering
    T_in: float = 1.0
    outlet_p: float = 0.0                # gauge pressure at the outlet


def pipe_problem(radius, setup: PipeSetup = PipeSetup()):
    """Mesh and boundary data for a pipe of the given radius (differentiable in `radius`)."""
    z = geometric_nodes(0.0, setup.length, setup.nz)
    mesh = make_mesh(z, pipe_wall(z, radius), setup.nr, setup.beta)
    r_face = mesh.face_center_i[0, :, 1]
    mean_u = setup.volume_flow / (jnp.pi * radius ** 2)
    bc = BoundaryData(inlet_u=2.0 * mean_u * (1.0 - (r_face / radius) ** 2),
                      inlet_v=jnp.zeros(setup.nr),
                      inlet_T=setup.T_in * jnp.ones(setup.nr),
                      outlet_p=setup.outlet_p)
    return mesh, bc


def initial_state(mesh, bc: BoundaryData, pressure_gradient=0.0):
    """Initial guess: inlet velocity profile copied downstream, v = 0, T = inlet T, and
    p' = outlet value + pressure_gradient * (distance to the outlet).

    A rough pressure gradient (e.g. Poiseuille, 8 μ ū / R²) cuts cold-start Newton iterations
    several-fold when the pressure drop is large.
    """
    nz, nr = mesh.shape
    z = mesh.cell_center[..., 0]
    z_out = mesh.node[-1, 0, 0]
    q = jnp.zeros((nz, nr, N_VAR))
    q = q.at[..., P].set(bc.outlet_p + pressure_gradient * (z_out - z))
    q = q.at[..., U].set(jnp.broadcast_to(bc.inlet_u, (nz, nr)))
    return q.at[..., T].set(jnp.broadcast_to(bc.inlet_T, (nz, nr)))


# ---------------------------------------------------------------------------
# Paper nozzle (Li et al. 2025) at the experimental operating point
# ---------------------------------------------------------------------------

class NozzleSetup(NamedTuple):
    """Straight-cone nozzle at the paper's conditions. Dimensional inputs in SI units."""
    nozzle: ConeNozzle = PAPER_CASE_10
    flow_slm: float = 1.2            # standard litres per minute
    rho_std: float = 1.293           # kg/m^3 of a "standard litre" (0 °C, 1 atm); an assumption, not stated in the paper
    T_in: float = 300.0              # K, inlet static temperature
    p_out: float = 68e3              # Pa, outlet static pressure
    n_converging: int = 80
    n_throat: int = 60
    nr: int = 40
    beta: float = 2.5                # wall clustering
    size_ratio: float = 0.1          # last/first converging-cell width


def sutherland_si(T_K):
    """Dynamic viscosity of air [Pa s], Sutherland's law."""
    return 1.716e-5 * (T_K / 273.15) ** 1.5 * (273.15 + 110.4) / (T_K + 110.4)


def nozzle_reference(setup: NozzleSetup) -> Reference:
    """Reference state: length R_n, temperature T_in, density such that p_ref = p_out."""
    R_gas = Reference(1.0, 1.0, 1.0).R_gas
    return Reference(length=setup.nozzle.R_n, density=setup.p_out / (R_gas * setup.T_in),
                     temperature=setup.T_in)


def nozzle_flow_params(setup: NozzleSetup) -> FlowParams:
    ref = nozzle_reference(setup)
    mu_nd = sutherland_si(setup.T_in) / (ref.density * ref.velocity * ref.length)
    return FlowParams(gamma=1.4, Pr=0.71, mu_ref=float(mu_nd),
                      sutherland_S=SUTHERLAND_AIR_K / setup.T_in, p_offset=1.0)


def nozzle_problem(mass_fraction, setup: NozzleSetup = NozzleSetup(), half_angle=None):
    """Non-dimensional mesh and BCs (lengths in units of R_n) for the cone nozzle.

    mass_fraction scales the inlet mass flow (1.0 = the paper's 1.2 slm); it is used for
    continuation from a slow flow up to the operating point. half_angle (radians) overrides
    setup.nozzle.half_angle. Both are differentiable.
    """
    ref = nozzle_reference(setup)
    c = setup.nozzle
    theta = c.half_angle if half_angle is None else half_angle
    nd = ConeNozzle(R_n=1.0, L_in=c.L_in / c.R_n, L_n=c.L_n / c.R_n, half_angle=theta)
    z = nozzle_axial_nodes(nd, setup.n_converging, setup.n_throat, setup.size_ratio)
    mesh = make_mesh(z, cone_nozzle_wall(z, *nd), setup.nr, setup.beta)

    mdot = setup.flow_slm * 1e-3 / 60.0 * setup.rho_std                 # kg/s
    G_si = mdot / (jnp.pi * (nd.R_in * ref.length) ** 2)                 # uniform ρu at the inlet
    G = mass_fraction * G_si / (ref.density * ref.velocity)
    nr = setup.nr
    bc = BoundaryData(inlet_u=jnp.zeros(nr), inlet_v=jnp.zeros(nr), inlet_T=jnp.ones(nr),
                      outlet_p=0.0, inlet_mass_flux=G * jnp.ones(nr))
    return mesh, bc


def nozzle_initial_state(mesh, bc: BoundaryData):
    """Quasi-1D guess: plug velocity u = G A_in / A(z) at ρ = 1, p' = 0, T = 1."""
    nz, nr = mesh.shape
    R_wall = mesh.node[:-1, -1, 1]
    R_in = mesh.node[0, -1, 1]
    u = bc.inlet_mass_flux[0] * (R_in / R_wall) ** 2
    q = jnp.zeros((nz, nr, N_VAR))
    q = q.at[..., U].set(jnp.broadcast_to(u[:, None], (nz, nr)))
    return q.at[..., T].set(1.0)
