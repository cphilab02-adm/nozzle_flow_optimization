# AGENTS.md

Guidance for AI coding agents working in this repository.

## People
- **Liwei** — colleague on this project. The project lead often dictates by voice, so the name may show up as
  **"Leeway"** (or a similar spelling). Treat "Leeway" as Liwei. Always write the name as **Liwei**.

## Project
Adjoint-based shape optimization of the outer wall of an axisymmetric aerosol nozzle, written in JAX. The reference
paper is `hogan_optimization.pdf` (Li et al., J. Aerosol Sci. 184 (2025) 106516). The plan, phases and design decisions
are in [ROADMAP.md](ROADMAP.md); read it before making changes.

## Standing design decisions
- Compressible, density-based, 2nd-order cell-centred finite volume method on a structured, algebraic, differentiable mesh.
- Steady state from Newton with pseudo-transient continuation. No segregated pressure-Poisson / SIMPLE-type algorithms.
- Gradients come from the discrete adjoint of the converged residual. Jacobians are exact (JAX autodiff with colouring), never finite differences.
- Keep everything differentiable: smooth limiters (van Albada), smoothed entropy fix, no hard switches.
- float64 everywhere. The target is the M-series Mac CPU, with NVIDIA GPU as an option.

## Push checklist (do this for every push)
The project lead wants every push documented the same way:
1. **Tests:** `.venv/bin/python -m pytest -q` must pass. If anything fails or is skipped, say so in the presentation README.
2. **Figures:** re-run the relevant `examples/` scripts. If new work shows a CFD result, add an example that plots the actual flow fields
   (velocity, pressure, etc.), not just convergence numbers.
3. **Presentation folder:** create `presentation/YYYY-MM-DD_<short-topic>/` containing
   - `README.md` summarizing what was done in this push: what was built, results (with numbers vs theory/reference), tests,
     open issues, next steps, and how to reproduce;
   - `images/` with copies of the figures, embedded in the README (`examples/output/` is gitignored; `presentation/` images are committed).
4. **Index:** add a row (newest first) to `presentation/README.md`.
5. **Top-level docs:** update the status section of `README.md` (and `ROADMAP.md` if plans changed).
6. **Commit and push** to `origin main`.

## Code style
- The code must be easy for a graduate student to read and modify: pure functions, `NamedTuple` containers, one physical
  idea per function, and a docstring stating the equation each function implements.
- Minimal dependencies: `jax`, `numpy`, `scipy`, `matplotlib`.
- Every feature comes with a `pytest` test (MMS, analytic solutions, Taylor tests, adjoint vs finite-difference checks).
