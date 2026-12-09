# Adjoint-Based Nozzle Wall Optimization in JAX — Feasibility & Roadmap

Reference paper: Li, Relling, …, Hogan Jr., Tamadate, *Optimization of nozzle geometry for virtual
impaction across more than one decade in particle size*, J. Aerosol Sci. 184 (2025) 106516
(`hogan_optimization.pdf`, open access CC BY).

**Decision (2026-12-03): build a compressible solver from day one.** The steady state is found with
Newton (pseudo-transient continuation), and gradients come from a discrete adjoint. An earlier draft planned
an incompressible artificial-compressibility code first, with compressibility added later. We dropped that
because the paper's flow is near-sonic, and the incompressible code would have been thrown away.

**Status (2026-12-04):** Phases 0–3 are done; see [presentation/](presentation/README.md). Finding from Phase 3: the paper's
stated inlet mass flow (1.2 slm) and inlet pressure (≈102 kPa) cannot both hold, because 1.2 slm exceeds the throat's choked
mass flow at 102 kPa. Until the authors clarify, we run at the paper's *pressures* (102 → 68 kPa, ≈0.84 slm in our model).
The numbering below changed slightly in practice: "Phase 2" = compressible pipe vs Fanno, "Phase 3" = Case 10 nozzle.

---

## 0. Short answers

| Question | Answer |
|---|---|
| **1. Are the geometries available?** | **Partly.** The paper gives the *parameter family* (Table 1, Fig. 1) and the parameters of three built nozzles (Table 2). That is enough to rebuild straight-cone nozzles exactly. The rule for the **curved (concave/convex) converging section is only in the Supporting Information**, which is not in this repo. There are no coordinates or CAD for the 148 cases, and the reference nozzle (Eilts et al. 2023) is not dimensioned here. |
| **2. Can we write an axisymmetric JAX solver suited to adjoint optimization?** | **Yes.** The solver uses a compressible, density-based, 2nd-order cell-centred FV discretization on a structured, body-fitted, differentiable mesh. Pressure comes from the equation of state, so **there is no pressure-Poisson solve**. We solve the steady residual $R(q,\alpha)=0$ with Newton, using exact JAX Jacobians. Gradients come from the **discrete adjoint** of that residual, which reuses the Newton LU factorization. |
| **3. Roadmap** | Section 3: scaffolding → pipe (low Mach, then higher Mach) → convergent nozzle up to the paper's conditions → plug-flow wall optimization → particle-focusing "Score" optimization. |

---

## 1. What the paper gives us (geometry & setup)

### 1.1 Parameterization (Table 1, Fig. 1)

| Parameter | Symbol | Value(s) |
|---|---|---|
| Straight nozzle length | $L_n$ | 2 mm |
| Nozzle (throat) diameter | $d_n = 2R_n$ | 0.356 mm ($R_n$ = 0.1778 mm) |
| Inlet (converging) length | $L_{in}$ | 1, 5, 10, 15, 20 mm |
| Inlet full angle | $2\theta$ | $\tfrac{2}{9}\pi \dots \tfrac{8}{9}\pi$ (7 values) |
| Inlet diameter | $d_{in}$ | $2(L_{in}\tan\theta + R_n)$ |
| Mid-length radius ("half inlet diameter") | $d_c$ | $n\delta$, $n=0..9$, $\delta = d_{in}-d_n$ *(as printed; see below)* |

The wall is a straight tube of radius $R_n$ for $0 \le z \le L_n$. A converging section runs from $(z=L_n, r=R_n)$ to
$(z=L_n+L_{in}, r=d_{in}/2)$, and its radius at mid-length $L_{in}/2$ is set by $d_c$.
$d_c$ selects straight, concave or convex profiles (Fig. 1 shows a concave left wall and a convex right wall).

* **Can be rebuilt exactly:** the straight-cone members. I checked Case 10 ($L_{in}$=5 mm, $2\theta$=0.2π): it gives
  $d_{in}/2 \approx 10.1 R_n$, which matches Fig. 1 (≈10.5 $R_n$).
* **Ambiguous:** $d_c = n\delta$ with $\delta = d_{in}-d_n$ cannot be literal, because it would exceed $d_{in}$. It is probably
  a fraction of $(d_{in}/2 - R_n)$ measured from the axis. The curve's functional form is in the **Supporting Information**.
* **Built nozzles (Table 2):**
  * Case 10 "Long inlet": $L_n$=2 mm, $d_n$=0.356 mm, $L_{in}$=5 mm, $2\theta$=2π/9 (sim) → 0.2π (machined)
  * Case 34 "Short inlet": $L_n$=2 mm, $d_n$=0.356 mm, $L_{in}$=1 mm, $2\theta$=3π/9 (sim) → 0.242π (machined)
  * Multi-nozzle: $L_n$=3 mm, $d_n$=0.571 mm, $L_{in}$=5 mm, $2\theta$=0.194π
  * Receiving tube: 0.50 mm gap and 0.64 mm diameter (Fig. 2 inset)
* **Not available:** the coordinates of the 148 simulated cases, the reference nozzle (Eilts et al. 2023, J. Aerosol Sci. 167, 106076), CAD, and the mesh-study details.

**Action:** download the Supporting Information (DOI 10.1016/j.jaerosci.2024.106516) into this repo. If the curve
rule is still unclear, email the corresponding authors.

### 1.2 Their CFD setup (our validation target)
* OpenFOAM v2212, 2D axisymmetric, BlockMesh hexes, 3.6 µm cells in the nozzle, 10⁴–10⁵ cells.
* Steady, laminar, compressible ideal gas, SIMPLE.
* BCs: inlet mass flow 1.2 slm (uniform), walls no-slip, axis symmetry, outlet zero-gradient velocity with p = 68 kPa.
* Results (Fig. 5): inlet ≈ 102 kPa, throat velocity 274–300 m/s.
* Objective "Score" (Eq. 1): $P(d_p) = (2r_c/d_{in})^2$, where $r_c$ is the critical inlet radius whose particles exit inside
  $r \le \sqrt{0.1}R_n$ (= 56 µm). Score $=10\cdot\int P\,d\log d_p / \int d\log d_p$ over 100 nm–10 µm, with a maximum of 10. Best case (Case 10) ≈ 5.8.

### 1.3 Flow regime and its implications
* **Mach range:** about 0.01 at the inlet (area ratio ~100) to about 0.9 at the throat. The solver must stay accurate at both ends,
  which requires a low-Mach dissipation fix (§2.3).
* **Pressure ratio 0.67** is above the choking ratio of 0.528, so the outlet is subsonic and a fixed static-pressure outlet BC is valid.
  Monitor the exit Mach number in every design.
* **Re ≈ 4,750** at the throat (mass-flux based, so it does not depend on density), and the flow is laminar.
* **Laminar entrance length** ≈ 0.05·Re·d ≈ 84 mm ≫ $L_n$ = 2 mm. At the paper's conditions the exit profile is therefore
  already nearly plug. To make the plug-flow demo (Phase 4) a real test, run it at lower flow rate or Re.
* **Particle physics needs the compressible field.** The mean free path scales as 1/p, so the slip correction for 100 nm
  particles changes as pressure falls from 102 to 68 kPa.
* **Note on "du/dr = 0 at the axis":** symmetry forces $\partial u/\partial r = 0$ at $r=0$ for every smooth axisymmetric
  flow, so that condition alone is always satisfied. "Locally plug flow" has to be stated over a finite core (§3, Phase 4).

---

## 2. Key design decisions

### 2.1 Adjoint strategy: differentiate the converged discrete residual

Write the discretized steady equations as $R(q, X(\alpha)) = 0$. Here $q$ holds the cell unknowns, $X$ is the mesh, and
$\alpha$ are the wall-shape parameters. For an objective $J(q, X(\alpha))$:

$$
\left(\frac{\partial R}{\partial q}\right)^{\!T}\lambda = -\left(\frac{\partial J}{\partial q}\right)^{\!T},
\qquad
\frac{dJ}{d\alpha} = \frac{\partial J}{\partial \alpha} + \lambda^T \frac{\partial R}{\partial \alpha}.
$$

* All partial derivatives are **exact derivatives of the discrete code**, computed with JAX autodiff (`jvp`/`vjp`).
* The path to the steady state (pseudo-time, Newton, number of iterations) **does not enter the gradient**.
* The cost of one gradient is independent of the number of shape parameters: one forward solve, one adjoint solve, and one `vjp`.

```python
q, lu = newton_solve(alpha)                                   # forward (factorization kept)
J, (dJdq, dJda) = jax.value_and_grad(objective, (0, 1))(q, alpha)
lam = lu.solve(-dJdq.ravel(), trans="T")                      # adjoint: reuse LU, transposed
_, R_vjp = jax.vjp(lambda a: residual(q, a), alpha)           # dR/dalpha through mesh generation
dJ_dalpha = dJda + R_vjp(lam.reshape(q.shape))[0]
```

### 2.2 Why compressible + Newton (and no elliptic solve)

* In a compressible, density-based formulation, pressure comes from the equation of state, $p = \rho R_g T$. There is no
  incompressibility constraint and therefore **no pressure-Poisson equation**. This is the same structure SU2 uses for its discrete adjoint.
* The steady problem is stiff because of the Mach range 0.01–0.9. Explicit pseudo-time marching handles that badly. **Newton with
  pseudo-transient continuation (PTC) and a sparse direct LU** is insensitive to it:
  $(\tfrac{V}{\Delta\tau}M + J)\,\Delta q = -R$, where $M$ is the transformation matrix from the solved (primitive) variables to the conservative variables.
  $\Delta\tau$ grows by switched evolution relaxation (SER) until the iteration becomes pure Newton.
* The LU from the last Newton step **solves the adjoint as well** (`trans='T'`), at the cost of about one back-substitution.
* The alternatives were rejected: SIMPLE/PISO (segregated Poisson loops, messy adjoint), projection methods (transient, Poisson every step),
  and incompressible artificial compressibility (the wrong physics for this nozzle).

### 2.3 Governing equations and discretization

**Variables.** We solve for **primitive variables $q = (p', u, v, T)$**, where $p' = p - p_{ref}$ is a gauge pressure. This conditions
much better at low Mach, avoids round-off in $p \approx 10^5$ Pa plus tiny changes, and makes the BCs natural. Conservative variables
$U = (\rho, \rho u, \rho v, \rho E)$ are formed from $q$ inside the residual.

**Axisymmetric equations** (per radian, stress form), with coordinates $(z,r)$ and velocities $(u,v)$, integrated over a meridional cell of planar area $A$:

$$
\partial_z (r\,\mathbf F) + \partial_r (r\,\mathbf G) = \mathbf S, \qquad
\mathbf S = \big(0,\; 0,\; p - \tau_{\theta\theta},\; 0\big)^T,\quad \tau_{\theta\theta} = 2\mu\big(\tfrac{v}{r} - \tfrac13\nabla\!\cdot\!\mathbf u\big),
$$

where $\mathbf F$ and $\mathbf G$ hold the inviscid fluxes minus the viscous stress and heat flux (Fourier law). The gas is ideal, viscosity follows Sutherland's law, and $Pr = 0.71$.
Faces carry the factor $r_f$, so at the axis $r_f = 0$ and the axis flux vanishes automatically. Axis ghost cells mirror $p', u, T$ (even) and $v$ (odd).

**Spatial discretization (2nd order and smooth, so Newton and the adjoint behave):**
* Cell-centred FV on a **structured curvilinear (i, j) mesh**, stored as dense `(Nz, Nr)` arrays. Every operation is an array slice, with no gather/scatter.
* Convective terms: MUSCL reconstruction of primitive variables along grid lines (κ = 1/3), with the **van Albada limiter** (or none). No minmod or superbee.
* Interface flux: **Roe with low-Mach preconditioned dissipation (Weiss–Smith type)**. A standard Roe or Rusanov flux adds dissipation that scales like
  $1/M$, which ruins accuracy in the M ≈ 0.01 inlet region. Use a **smoothed $|\lambda|$** (entropy fix $\sqrt{\lambda^2+\delta^2}$). Avoid hard switches,
  such as those in standard AUSM.
* Viscous terms: face gradient = average of the Green–Gauss cell gradients, corrected along the cell-to-cell vector. Treat it fully implicitly.
* Residual stencil: a 5×5 box. This sets the Jacobian colouring (§2.5).

**Boundary conditions (characteristic-consistent):**
* Inlet: mass flow rate and total temperature $T_0$ are prescribed, with uniform velocity as in the paper. Pressure is extrapolated.
* Outlet: static pressure is prescribed (68 kPa at paper conditions). Velocity and temperature are extrapolated. Valid only while the exit is subsonic.
* Wall: no-slip, adiabatic (or isothermal at 300 K; to be decided against the paper's setup).
* Axis: mirror ghost cells.

**Nondimensionalization:** reference length $R_n$, reference state at the inlet, and Re, M, Pr as the governing parameters.

### 2.4 Mesh: algebraic and differentiable
$z = z(\xi)$ and $r = R_w(z;\alpha)\,s(\eta)$, where $s$ is a tanh wall-clustering map.
* The mesh is a closed-form function of $\alpha$, so **mesh sensitivities come for free** through autodiff. There is no mesh-deformation solver.
* Particle location is analytical: $\xi$ from $z$, then $\eta = s^{-1}(r/R_w(z))$, then bilinear interpolation in index space.
* Limitation: large cone angles (2θ ≳ 0.6π) give skewed cells. The best-scoring geometries have small θ. Transfinite interpolation can fix this later.

### 2.5 Fast exact Jacobians
* The residual stencil fits in a 5×5 box, so the cells can be **coloured with 25 colours**. Then 25 colours × 4 variables = **100 batched `jvp`s
  recover the whole sparse Jacobian exactly**, independent of mesh size. Decompress into scipy CSR with a precomputed sparsity pattern.
* Linear solves on the M5: `scipy.sparse.linalg.splu` (SuperLU) or UMFPACK (`scikit-umfpack`). PARDISO/MKL is not available on Apple Silicon.
  For 10⁴–10⁵ cells this takes seconds. Low-Mach ill-conditioning is harmless to a direct solver.
* If memory or GPU limits bite: matrix-free GMRES with exact `jvp`/`vjp`, preconditioned by the LU of a first-order Jacobian.
* Check: a Taylor test $R(q+\epsilon\delta q) - R(q) - \epsilon J\delta q = O(\epsilon^2)$ runs in the test suite.

### 2.6 Hardware
* **M5 (CPU backend), float64** (`jax.config.update("jax_enable_x64", True)`). Newton and adjoint consistency need it.
* **Apple GPU (`jax-metal`):** historically experimental and float32-only. Do not plan on it.
* **NVIDIA GPU:** the same code runs unchanged. FP64 throughput matters: data-center cards are good, consumer RTX cards are slow at FP64.
  The big GPU win is `vmap` over designs, particle sizes and seed radii.

### 2.7 Readability conventions (for graduate students)
* Pure functions only: `residual(q, mesh, params)`, `make_mesh(alpha)`, `objective(q, mesh)`. Use `NamedTuple`s for mesh and parameters.
* One physical idea per function (`muscl_reconstruct`, `roe_flux_lowmach`, `viscous_flux`, `axis_ghost_cells`, …), each with a docstring stating its equation.
* Minimal dependencies: `jax`, `numpy`, `scipy`, `matplotlib` (optional: `optax`, `scikit-umfpack`).
* Every phase ships with `pytest` tests that fail loudly, plus an example script that makes the plots.

---

## 3. Roadmap

Effort estimates assume one graduate student who knows FV CFD but is new to JAX. They are rough.

### Phase 0 — Scaffolding (≈ 1 week)
* Repo layout (§5), `pyproject.toml`, `pytest`, float64 enabled globally.
* Wall parameterizations: `pipe(R, L)`, `cone(L_n, R_n, L_in, theta)`, `paper_family(L_in, theta, n)`, `bspline_wall(alpha)`.
* `make_mesh`: algebraic mesh plus metrics (face $r_f\,\mathbf n\,dS$, cell volumes $\int r\,dA$), with plotting.
* Gas model: ideal gas, Sutherland viscosity, primitive ↔ conservative conversions and their Jacobian $M$.
* ✅ Tests: cell volumes sum to the analytical domain volume; $\sum_f \mathbf S_f = 0$ for every cell; primitive ↔ conservative round trip.

### Phase 1 — Pipe at low Mach (≈ 3–5 weeks)
1. Residual: low-Mach Roe + MUSCL + viscous terms + heat flux + characteristic BCs.
2. Coloured Jacobian, then PTC Newton.
3. Adjoint driver (§2.1).

✅ **Pass criteria** (M ≈ 0.01–0.05, where the results must match incompressible theory)
* **Method of Manufactured Solutions** for the full compressible axisymmetric equations: observed order ≈ 2. This is the most important test.
* Fully developed Hagen–Poiseuille: $u = 2\bar U(1-r^2/R^2)$ and $\Delta p = 8\mu L Q/(\pi R^4)$.
* Developing flow: entrance length vs the Durst et al. (2005) correlation.
* **Low-Mach accuracy check:** the solution does not change as M drops from 0.05 to 0.005 at fixed Re. If it does, the dissipation fix is wrong.
* Newton converges to $\|R\| < 10^{-10}$ in < 30–50 iterations.
* **Analytical adjoint check:** for $J = \Delta p$ and $\alpha = R$ at fixed $Q$, $dJ/dR = -4\Delta p/R$ (low Mach). The adjoint must also match
  central finite differences to 6+ digits for a multi-parameter B-spline wall.

### Phase 2 — Pipe at higher Mach (≈ 1–2 weeks)
* Raise the flow rate until compressibility matters (M up to about 0.8 at the exit).
* ✅ Compare against **Fanno flow** with laminar friction for the Mach and pressure distribution along the pipe.
* ✅ Gradient checks still pass. Newton converges with Mach continuation.

### Phase 3 — Convergent nozzle up to paper conditions (≈ 2–3 weeks)
* Cone + straight throat (Cases 10 and 34) and a B-spline wall. Run first at low flow rate, then ramp to 1.2 slm with an outlet at 68 kPa.
* ✅ Inviscid core vs isentropic area–Mach relations. Mass conservation at every z-station to machine precision.
* ✅ Mesh convergence at 3 levels (with Richardson extrapolation of the inlet pressure and the exit centreline velocity).
* ✅ **Reproduce the paper's Fig. 5:** inlet ≈ 102 kPa and throat velocity 274–300 m/s. Cross-check against OpenFOAM `rhoSimpleFoam` on the same geometry.
* ✅ Adjoint vs FD with respect to the converging-section B-spline coefficients.
* Document how the mesh quality limit scales with cone angle, and track the exit Mach number.

### Phase 4 — Wall optimization for a plug-flow core (≈ 2–3 weeks)
* **Design variables:** about 8–16 B-spline coefficients of $R_w(z)$ in the converging section. Endpoints ($R_n$ at the throat, $d_{in}/2$ at the inlet)
  and $L_{in}$ are fixed. Bounds keep $R_n \le R_w \le d_{in}/2$. Optional constraints: monotone radius and minimum wall radius of curvature.
* **Objective options** at the exit plane (or at the throat entrance), with $r_* = \sqrt{0.1}R_n$:
  * Core flatness: $J = \int_0^{r_*}\big(u(r)-\bar u_{core}\big)^2 r\,dr$
  * Gradient form: $J = \int_0^{r_*}(\partial u/\partial r)^2 r\,dr$
  * Curvature at the axis: $(\partial^2 u/\partial r^2)|_{r=0} \to 0$
  * Optionally add a radial-velocity penalty $\int_0^{R_n} v^2 r\,dr$, so that streamlines exit parallel.
* **Optimizer:** `scipy.optimize.minimize` (L-BFGS-B, or SLSQP for constraints) with exact gradients. Each Newton solve is warm-started from the previous design.
* Run at a reduced flow rate or Re so the objective is non-trivial (§1.3). Also show the result at paper conditions.
* ✅ Objective decreases monotonically. The optimum is mesh-converged. Gradient checks pass at the optimum.

### Phase 5 — Particle tracking and Score optimization (≈ 3–5 weeks)
* Particle equation of motion: $\dot{\mathbf x}=\mathbf v$, $\dot{\mathbf v} = (\mathbf u_f(\mathbf x)-\mathbf v)\,f(Re_p,Kn)/\tau_p$.
  It uses Cunningham slip with the **local** mean free path from the compressible $p, T$ field, and the Singh et al. (2022) drag model.
* **Trick:** integrate with **z as the independent variable** (valid when $u_z<0$ everywhere). A fixed number of RK4 steps in `lax.scan` gives no
  termination events, so the tracker is fully differentiable. Track signed $r$ so overfocused particles cross the axis.
* Smooth Score surrogate: $P(d_p) \approx \sum_k w_k\,\sigma\!\big((r_* - |r_{exit,k}|)/\varepsilon\big)\,(1-\text{dep}_k)$, with ε-continuation.
  Alternatively, compute $r_c$ by a root find with an implicit-function gradient. Always report the true Score as well.
* `vmap` over particle sizes and seed radii. $\partial J/\partial q$ for the adjoint comes from autodiff through the interpolation.
* ✅ Tracker validated against analytical Stokes-limit trajectories.
* ✅ **Recompute the Score for Cases 10, 34 and a few others against the paper's Fig. 7** (Case 10 ≈ 5.8).
* Optimize the Score starting from Case 10. Hand the optimum to the group for transient/turbulent verification (their rhoPimpleFoam + k-ω SST setup) and for machining.

### Phase 6 — Scaling (optional, in parallel)
* Matrix-free Newton–Krylov with a first-order-Jacobian preconditioner on GPU.
* `vmap` across designs for robustness studies (manufacturing tolerances, flow-rate sweeps such as 12 vs 40 L/min).

---

## 4. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Curved-profile rule unknown (SI missing) | Get the SI. Meanwhile, the B-spline wall contains straight, concave and convex shapes |
| Low-Mach inaccuracy at the inlet (M ≈ 0.01) | Preconditioned Roe dissipation, plus the Phase 1 test that the solution does not change as M drops |
| Exit goes sonic or choked for aggressive designs | Monitor the exit Mach number. Add a constraint, or extend the domain downstream with a supersonic-capable outlet |
| Newton fails from a cold start | PTC with SER, Mach/flow-rate continuation, Re continuation, warm starts between designs |
| Non-smooth flux or limiter breaks Newton or the adjoint | van Albada, smoothed $\lvert\lambda\rvert$, no hard switches |
| Mesh skew at large cone angles | Restrict θ, or use transfinite interpolation with wall-normal lines |
| Non-smooth Score | Sigmoid surrogate with ε-continuation, or implicit $r_c$. Always report the true Score |
| Optimizer exploits the mesh (wiggly walls) | Few B-spline DOFs, curvature penalty, re-check optima on a finer mesh |
| Sparse LU memory at large N | Preconditioned GMRES path (§2.5) |

## 5. Proposed layout

```
nozzle_opt/
  geometry.py     # wall shapes: pipe, cone, paper family, B-spline
  mesh.py         # algebraic structured mesh + FV metrics (axisymmetric)
  gas.py          # ideal gas, Sutherland, primitive <-> conservative
  reconstruct.py  # MUSCL, limiters
  fluxes.py       # low-Mach Roe convective flux, viscous stress + heat flux
  boundary.py     # ghost cells: inlet, outlet, wall, axis
  residual.py     # R(q; mesh, params): the one function everything differentiates
  jacobian.py     # colouring + sparse assembly from batched jvp
  solver.py       # PTC Newton
  adjoint.py      # value_and_grad via discrete adjoint
  objectives.py   # Δp, plug-flow core, particle Score
  particles.py    # differentiable tracker
  optimize.py     # scipy/optax drivers
tests/            # MMS, Poiseuille, low-Mach invariance, Fanno, Δp ∝ R⁻⁴ adjoint, Taylor tests, FD gradient checks
examples/         # 01_pipe.py, 02_pipe_high_mach.py, 03_nozzle.py, 04_plug_flow_opt.py, 05_score_opt.py
```

## 6. Open decisions
1. **Plug-flow demo conditions:** the reduced flow rate or Re, and which plane defines "exit" (throat entrance or nozzle outlet).
2. **Design freedom:** keep $L_{in}$, $d_{in}$, $L_n$, $R_n$ fixed and only reshape the converging wall (recommended first), or free them too?
3. **Wall thermal BC:** adiabatic or isothermal (300 K), to match the paper's OpenFOAM setup.
4. **Manufacturing constraints** from the machine shop: minimum curvature radius, monotone radius.
5. **GPU:** which card? This decides whether FP64 GPU runs make sense.
