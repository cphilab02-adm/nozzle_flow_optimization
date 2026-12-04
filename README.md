# Nozzle Flow Optimization

Adjoint-based shape optimization of axisymmetric aerosol nozzles, written in JAX.

## What this project is

Virtual impactors use a converging nozzle to concentrate airborne particles. The shape of the nozzle's converging wall decides
how well particles across a wide size range (≈100 nm–10 µm) are focused toward the axis. The reference study,
Li et al., *Optimization of nozzle geometry for virtual impaction across more than one decade in particle size*,
J. Aerosol Sci. 184 (2025) 106516 ([`hogan_optimization.pdf`](hogan_optimization.pdf)), screened about 150 nozzle geometries
by brute force with OpenFOAM.

This project replaces brute-force screening with **gradient-based optimization of the wall shape**:

- a compressible, axisymmetric, 2nd-order finite-volume flow solver written in JAX;
- steady solutions from Newton's method, with exact Jacobians from automatic differentiation;
- shape gradients from a **discrete adjoint**, so one gradient costs about one extra linear solve, however many shape parameters there are;
- a differentiable particle tracker, so particle focusing itself can be the optimization objective.

It runs in float64 on Apple-silicon CPUs (M-series Macs), and optionally on NVIDIA GPUs. The code is written to be read and modified by graduate students.

## Status and roadmap

The project is in its planning stage, and **[ROADMAP.md](ROADMAP.md) is the main working document**. It covers:

- what geometry information the paper provides;
- the solver design and the reasons behind each choice;
- the phased plan: pipe flow → convergent nozzle at the paper's conditions → plug-flow wall optimization → particle-focusing Score optimization;
- the validation test that gates each phase.

### Current status
- **Phase 0 (done):** differentiable structured axisymmetric mesh, with exact volumes and face areas.
- **Phase 1 (done):** compressible residual (low-Mach Roe + MUSCL + viscous terms), an exact coloured Jacobian, PTC-Newton, and the discrete adjoint.
  Hagen–Poiseuille is reproduced at 2nd order, independent of Mach; the adjoint matches finite differences to 5×10⁻¹⁰.
- **Phase 2 (done):** compressible pipe (M 0.3 → 0.43) vs 1D Fanno-type theory. The gap falls to discretization level as M → 0 and grows as ≈0.5 M² from compressibility effects the 1D theory omits.
- **Phase 3 (done):** the paper's Case 10 nozzle (straight cone) at its operating pressures (102 → 68 kPa), mesh-converged to 0.06%.
  The nozzle adjoint (d p_in / d θ) matches FD to 1.6×10⁻¹⁰. **Finding:** the paper's stated 1.2 slm exceeds the choked mass flow of the throat at 102 kPa; see the presentation.
- **Next:** Phase 4, B-spline wall parameterization and the first adjoint-driven wall optimization.

See [presentation/](presentation/README.md) for figures from every push.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q            # full test suite (~1 min on an M5)
.venv/bin/python examples/00_mesh.py     # Case 10 mesh       -> examples/output/case10_mesh.png
.venv/bin/python examples/01_pipe.py     # pipe + adjoint demo -> examples/output/pipe.png
.venv/bin/python examples/02_pipe_fields.py  # CFD field plots -> examples/output/pipe_fields_*.png
.venv/bin/python examples/03_pipe_fanno.py   # compressible pipe vs Fanno -> examples/output/pipe_fanno*.png
.venv/bin/python examples/04_nozzle_case10.py # Case 10 nozzle (~4 min) -> examples/output/nozzle_case10_*.png
```

## Repository contents

| Path | Purpose |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Feasibility study, design decisions, phased plan |
| [AGENTS.md](AGENTS.md) | Guidance for AI coding agents working in this repo |
| [nozzle_opt/](nozzle_opt/) | Solver package: `geometry`, `mesh`, `gas`, `reconstruct`, `fluxes`, `boundary`, `residual`, `jacobian`, `solver`, `adjoint`, `objectives`, `cases` |
| [tests/](tests/) | pytest suite: mesh identities, exact Jacobian, Poiseuille order of accuracy, Mach invariance, adjoint vs FD |
| [examples/](examples/) | Runnable demos that write figures to `examples/output/` |
| [presentation/](presentation/README.md) | One summary folder per push, with figures; start here for progress |
| [hogan_optimization.pdf](hogan_optimization.pdf) | Reference paper (open access, CC BY 4.0) |

## Reference

L. Li, M. E. Relling, S. Islam, Y. Y. Knobloch, S. M. Eilts, B. A. Olson, C. J. Hogan Jr., T. Tamadate,
"Optimization of nozzle geometry for virtual impaction across more than one decade in particle size,"
*Journal of Aerosol Science* 184 (2025) 106516. https://doi.org/10.1016/j.jaerosci.2024.106516
