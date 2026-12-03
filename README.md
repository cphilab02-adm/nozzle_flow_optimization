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

## Repository contents

| File | Purpose |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Feasibility study, design decisions, phased plan |
| [AGENTS.md](AGENTS.md) | Guidance for AI coding agents working in this repo |
| [hogan_optimization.pdf](hogan_optimization.pdf) | Reference paper (open access, CC BY 4.0) |

## Reference

L. Li, M. E. Relling, S. Islam, Y. Y. Knobloch, S. M. Eilts, B. A. Olson, C. J. Hogan Jr., T. Tamadate,
"Optimization of nozzle geometry for virtual impaction across more than one decade in particle size,"
*Journal of Aerosol Science* 184 (2025) 106516. https://doi.org/10.1016/j.jaerosci.2024.106516
