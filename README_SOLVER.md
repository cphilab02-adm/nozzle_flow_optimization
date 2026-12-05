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
- **Phase 1 (core done):** compressible residual (low-Mach Roe + MUSCL + viscous terms), an exact coloured Jacobian, PTC-Newton, and the discrete adjoint.
  The pipe at M ≈ 0.008 reproduces Hagen–Poiseuille with 2nd-order convergence, and its error stays essentially the same as M drops from 0.04 to 0.002.
  Newton converges in about 5 iterations. The adjoint dΔp/dR matches finite differences to 5×10⁻¹⁰ and theory (−4Δp/R) to 2×10⁻⁴.
  Developing-flow entrance length is within 2.1% of the Durst et al. correlation. See [presentation/](presentation/README.md) for figures.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q            # full test suite (~40 s on an M5)
.venv/bin/python examples/00_mesh.py     # Case 10 mesh       -> examples/output/case10_mesh.png
.venv/bin/python examples/01_pipe.py     # pipe + adjoint demo -> examples/output/pipe.png
.venv/bin/python examples/02_pipe_fields.py  # CFD field plots -> examples/output/pipe_fields_*.png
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
