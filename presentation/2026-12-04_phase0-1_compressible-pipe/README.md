# 2026-12-04 — Phases 0–1: differentiable mesh, compressible solver, first adjoint gradient

**Summary.** We now have a working compressible, axisymmetric, 2nd-order finite-volume solver in JAX, with an
exact Newton solver and a discrete adjoint. On laminar pipe flow at low Mach it reproduces Hagen–Poiseuille at
2nd-order accuracy, independent of Mach number. Newton converges in 4–5 iterations, and **the adjoint shape gradient
matches finite differences to 5×10⁻¹⁰**. This is the "can we do this at all?" milestone from the [roadmap](../../ROADMAP.md).

## What was built

| Module | What it does |
|---|---|
| `geometry.py` | Wall shapes: pipe, the paper's straight-cone nozzles (Cases 10 and 34), axial node spacing |
| `mesh.py` | Structured axisymmetric mesh generated algebraically from the wall radius, so its derivatives w.r.t. shape come from JAX |
| `gas.py` | Ideal gas, Sutherland viscosity, non-dimensionalization, primitive unknowns (p', u, v, T) |
| `reconstruct.py`, `fluxes.py` | MUSCL reconstruction; Roe flux with a low-Mach fix (Rieper 2011); viscous stresses and heat flux |
| `boundary.py` | Ghost-cell boundary conditions: inlet, outlet, axis, no-slip adiabatic wall |
| `residual.py` | The single function R(q) that everything differentiates |
| `jacobian.py` | Exact sparse Jacobian from 100 batched JAX derivatives (graph colouring), for any mesh size |
| `solver.py` | Newton with pseudo-transient continuation, sparse LU (SuperLU) |
| `adjoint.py` | Discrete adjoint gradient, reusing Newton's LU factorization (about 10 lines) |

There is no pressure-Poisson solve anywhere: pressure comes from the equation of state.

## Results

### 1. Mesh for the paper's Case 10 nozzle (straight-cone approximation)
![Case 10 mesh](images/case10_mesh.png)

Cells are clustered toward the wall, and there is a node exactly at the throat corner. Volumes and face areas are exact; tests check them
against analytic values, and check `jax.grad` of the mesh w.r.t. radius and cone angle against analytic derivatives.

### 2. Fully developed pipe flow (Re_D = 50, M = 0.0085, 48×16 cells)
![Developed pipe fields](images/pipe_fields_developed.png)

* The axial velocity is parabolic everywhere, and the pressure falls linearly.
* The temperature changes only by about 10⁻⁵: expansion cooling in the core and viscous heating at the wall, as expected at this Mach number.
* The radial velocity should be zero. It is about 6×10⁻⁵ ū, with a small **odd–even (checkerboard) pattern near the inlet** that decays
  downstream. This is a known open item (see below).

### 3. Comparison with theory, Newton convergence and the adjoint gradient
![Pipe validation](images/pipe.png)

| Check | Result |
|---|---|
| Velocity profile vs Hagen–Poiseuille | 0.25% L2 error at 48×16; **observed order 2.02 → 1.99** under refinement |
| Pressure gradient vs −8μū/R² | 0.08% at the finest mesh; observed order 1.99 |
| Mach invariance (M = 0.042 → 0.0017 at fixed Re) | Profile error 2.8×10⁻³ → 2.4×10⁻³; the low-Mach fix works |
| Newton convergence | ‖R‖ drops 10⁻¹¹ (relative) in 4 iterations, about 1.3 s on the M5 |
| **Adjoint dΔp/dR** | −7.641346×10⁻⁴. Central finite differences: same to **5×10⁻¹⁰**. Theory (−4Δp/R): same to 2×10⁻⁴ (discretization error) |

### 4. Developing pipe flow (uniform inlet, Re_D = 50, 120×24 cells)
![Developing pipe flow](images/pipe_fields_developing.png)

Newton converges from a cold, uniform start in 4 iterations. The CFD entrance length (where the centreline velocity reaches 99% of
its developed value) is **6.10 R**. The laminar correlation of Durst et al. (2005) gives **5.98 R**, a difference of 2.1%.

## Tests
23 pytest tests pass in about 40 s: mesh identities, flux consistency, gas at rest in the cone, an exact coloured Jacobian (pipe and
curved cone, both reconstruction schemes), Taylor test, Poiseuille order of accuracy, Mach invariance, and adjoint vs FD vs theory.

## Open items
* **Inlet checkerboard.** A small odd–even pattern appears in v near the inlet (|v| ≈ 6×10⁻⁵ ū, about 2% of the local Δp in pressure). It is likely the inlet
  ghost-cell treatment or the weak pressure–velocity coupling at low Mach. Fix it before the nozzle, whose inlet runs at M ≈ 0.01.
* **Adjoint step not yet compiled.** It takes 3.8 s, longer than the solve; compiling it with `jax.jit` should fix that.

## Next
1. Fix the inlet checkerboard; compile the adjoint step.
2. Phase 2: higher-Mach pipe vs Fanno flow.
3. Phase 3: Case 10 nozzle ramped to the paper's conditions (1.2 slm, 68 kPa outlet) and compared with Fig. 5.

## Reproduce
```bash
.venv/bin/python -m pytest -q
.venv/bin/python examples/00_mesh.py
.venv/bin/python examples/01_pipe.py
.venv/bin/python examples/02_pipe_fields.py
```
