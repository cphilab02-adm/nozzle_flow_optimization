# 2026-12-04 (b) — Phases 2–3: compressible pipe, the paper's Case 10 nozzle, and the nozzle adjoint

**Summary.**
* The solver now runs the paper's Case 10 nozzle (straight-cone approximation) at the paper's operating conditions, up to
  M ≈ 1. The results are mesh-converged to 0.06%.
* The adjoint shape gradient works on the real nozzle. The derivative of inlet pressure with respect to cone angle, at
  M ≈ 0.8 with a mass-flow inlet, matches finite differences to **1.6×10⁻¹⁰**.
* The paper's stated operating point (1.2 slm *and* ≈102 kPa at the inlet) is **physically inconsistent**. 1.2 slm exceeds
  the choked (maximum possible) mass flow of this throat at 102 kPa. This needs clarifying with the authors before we optimize
  for "their" conditions.
* Also in this push: the inlet checkerboard is fixed, the solver is ~8× faster for repeated designs, and the adjoint step is ~4000× faster.

## 1. Fixes and speed-ups since the last push

| Item | Before | After |
|---|---|---|
| Odd–even pressure mode near the inlet | ≈5% of ½ρū², decays only at 1st order | **≈0.02%**; the cause was constant (zero-gradient) extrapolation in the inlet/outlet ghost cells, replaced by linear extrapolation |
| Adjoint step | 3.8 s (not compiled) | **1 ms** after a one-time compile (`make_adjoint_gradient`) |
| Steady solve for a new design | 1.8 s (recompiled every design) | **0.23 s** (`make_steady_solver` takes the shape parameters at run time) |
| Warm-started Newton (continuation) | 30–89 iterations | **6–8 iterations** (start at high CFL; tolerance referenced to the cold-start residual) |

![Developed pipe flow after the fix](images/pipe_fields_developed.png)
*The radial velocity (3rd panel) is now a smooth inlet adjustment of ~2×10⁻⁵ ū. The odd–even stripes from the last push are gone.*

## 2. Phase 2: compressible pipe vs 1D friction-flow (Fanno) theory

Inlet M = 0.3, Re_D ≈ 145, adiabatic wall. Friction accelerates the flow to M = 0.43 and the pressure drops 31%.

![Fanno comparison](images/pipe_fanno.png)
![Compressible pipe fields](images/pipe_fanno_fields.png)

* Classic Fanno theory assumes a uniform (plug) profile. A version with the parabolic profile's momentum and kinetic-energy flux
  factors (4/3 and 2) is closer to the CFD.
* Neither 1D model includes the radial temperature variation that is clearly visible in the fields: viscous heating at the adiabatic
  wall (+2%) and expansion cooling in the core (−6%). So the right test is the **Mach sweep** (right panel). The gap to the
  1D model **falls to discretization level (0.2–0.3%) as M → 0** and grows like **≈0.5·M²** at higher Mach. It does not
  change with mesh refinement. This is what missing compressibility physics in the 1D model looks like, not a solver error.
* Cold-start Newton from a Poiseuille pressure guess: 20–25 iterations.

## 3. Phase 3: the paper's Case 10 nozzle

Set-up:
- straight cone, L_in = 5 mm, 2θ = 2π/9, throat 0.356 mm × 2 mm;
- laminar and compressible, with Sutherland viscosity and an adiabatic wall;
- inlet at 300 K with uniform mass flux; outlet at 68 kPa;
- mass flow ramped up by continuation;
- 100×32 cells, checked against 150×48.

### At the paper's inlet state (p_in = 102 kPa)
![Case 10 at 102 kPa](images/nozzle_case10_102kPa.png)

| Quantity | JAX CFD 100×32 | JAX CFD 150×48 | Paper (Fig. 5, Case 10) |
|---|---|---|---|
| Inlet pressure | 102.00 kPa | 101.94 kPa | ≈102 kPa |
| Max velocity | 256.3 m/s | 256.2 m/s | 274 m/s |
| Max Mach | 0.78 | — | — |
| Mass flow | **0.84 slm** | 0.84 slm | stated 1.2 slm |

The core velocity of 256 m/s equals the isentropic value for a 102 → 68 kPa expansion (257 m/s). The paper's 274 m/s corresponds to
a higher pressure ratio; in our CFD that is ≈0.93 slm and ≈108 kPa.

### The stated 1.2 slm cannot pass this throat at 102 kPa
![Inlet pressure vs mass flow](images/nozzle_case10_pressure_vs_flow.png)

* The maximum (choked, inviscid) mass flow through a 0.356 mm throat from 102 kPa and 300 K is
  **ṁ_max = A p₀ √(γ/RT₀) (2/(γ+1))^((γ+1)/(2(γ−1))) = 2.36×10⁻⁵ kg/s**.
* 1.2 slm is 2.41×10⁻⁵ kg/s (20 °C standard) or 2.59×10⁻⁵ kg/s (0 °C standard). Either way it is above ṁ_max, even with zero
  viscous losses. The ★ in the plot sits in the impossible region.
* With realistic viscous losses (CFD discharge coefficient ≈0.82), 1.2 slm needs **≈132 kPa** upstream, and the throat reaches M ≈ 1.

![Case 10 at 1.2 slm](images/nozzle_case10_1p2slm.png)
*At the stated 1.2 slm: 132 kPa at the inlet, 321 m/s, and local M = 1.02 at the outlet. That makes the subsonic outlet boundary condition marginal.*

**Likely explanations (for the authors to confirm):** the CFD used a different flow-rate convention, or the 102 kPa in the text and
the Fig. 5 colour bars (every case's bar tops out at exactly 102.0) is not the actual computed inlet pressure. The paper's experiments
used **1 L/min**, which is close to the 0.84–0.93 slm where our CFD reproduces the paper's quoted pressures and velocities.

### Adjoint on the nozzle
J = mean inlet pressure at fixed mass flow (p_in ≈ 102 kPa, M ≈ 0.8); design variable = cone half-angle θ.
The mesh, the inlet area and the inlet mass flux all depend on θ.

| | dJ/dθ (non-dimensional) |
|---|---|
| Adjoint | 2.5685500361×10⁻² |
| Central finite difference | 2.5685500366×10⁻² |
| Relative difference | **1.6×10⁻¹⁰** |

The adjoint costs 0.85 s here, including compilation.

## Tests
**28 tests pass in about 58 s.** New in this push:
- the inlet-checkerboard regression test;
- low-Mach agreement with the 1D model, plus the M² scaling of the gap;
- the exact Jacobian with the mass-flow inlet;
- the coarse Case 10 nozzle reaching 102 ± 3 kPa;
- the nozzle adjoint vs finite differences, θ derivative, to 10⁻⁷.

## Open items / decisions needed
1. **Operating point for optimization.** Use the paper's *pressures* (102 → 68 kPa, ≈0.84 slm in our model) or its *stated mass flow*
   (1.2 slm, which needs 132 kPa and is near-choked)? My recommendation is the pressures: that is the physical set-up, with atmospheric
   upstream and a vacuum pump downstream. Ideally, confirm with the authors.
2. **Curved-wall geometry rule.** It is still needed from the Supporting Information, to reproduce the curved cases exactly.
3. **Wall thermal BC.** Adiabatic for now; the paper's OpenFOAM set-up for the single nozzle doesn't say.
4. **OpenFOAM cross-check.** An independent `rhoSimpleFoam` run of the same straight-cone geometry would close the loop on the 256 vs 274 m/s difference.

## Next
Phase 4: parameterize the converging wall with B-splines and run the first adjoint-driven wall optimization (plug-flow core at the throat).

## Reproduce
```bash
.venv/bin/python -m pytest -q
.venv/bin/python examples/02_pipe_fields.py
.venv/bin/python examples/03_pipe_fanno.py
.venv/bin/python examples/04_nozzle_case10.py     # ~4 min on an M5
```
