# Nozzle optimization for particle focusing

Gradient-based and Bayesian optimization of the virtual-impactor nozzle of
Li et al., *Optimization of nozzle geometry for virtual impaction across more than one decade in particle size*,
J. Aerosol Sci. 184 (2025) 106516 ([`hogan_optimization.pdf`](hogan_optimization.pdf)).

This repository builds on the differentiable JAX flow solver from
[drryjoh/nozzle_flow_optimization](https://github.com/drryjoh/nozzle_flow_optimization).
The solver's own README is kept unchanged as **[README_SOLVER.md](README_SOLVER.md)**; read it for the
solver design, validation and quickstart. [ROADMAP.md](ROADMAP.md) and [presentation/](presentation/README.md)
are also from the original repository.

## What was added

| Path | Purpose |
|---|---|
| [nozzle_opt/nozzle.py](nozzle_opt/nozzle.py) | Nozzle geometry and flow setup at the paper's conditions. Two wall parameterizations: the paper's circular arc through three points (`arc_wall`) and a free-form wall with eight shape values. |
| [nozzle_opt/particles.py](nozzle_opt/particles.py) | Differentiable particle tracker and the Score: the paper's Eq. (1) with P = (2 r_f / d_in)² (`score_paper`), plus counting and smoothed variants. |
| [nozzle_opt/optimize.py](nozzle_opt/optimize.py) | `Problem`: objective value and adjoint gradient for a design vector, with warm-started flow solves. |
| [examples/03_inverse_design.py](examples/03_inverse_design.py) | Pipe test: recover a wall shape from its axis pressure. |
| [studies/](studies/) | Scripts that produced the results below. |
| [studies/results/](studies/results/) | Their outputs (JSON). |
| [page/](page/) | Interactive results page. |

## Optimization problem

Maximize the paper's Score over the paper's design family:

- **Objective:** Score = (A_total / A_focus) · ∫ P d log d_p / ∫ d log d_p, with A_total / A_focus = 10 and
  d_p from 100 nm to 10 µm (20 log-spaced diameters). P(d_p) = (2 r_f / d_in)², where r_f is the inlet radius
  inside which particles leave within r ≤ √0.1 R_n without touching the wall.
- **Design variables:** inlet length L_in, inlet half-angle θ, mid-length diameter d_c. The wall is the circle
  through the inlet corner, the mid-length point and the throat corner, as in the paper's Supporting Information.
- **Ranges:** 1 mm ≤ L_in ≤ 20 mm; 20° ≤ θ ≤ 58° (a second set of runs uses 5° ≤ θ); wall angle between 0° and 60° along the arc.
- **Fixed:** throat diameter 0.356 mm, throat length 2 mm, 1.2 standard L/min of air in, 68 kPa out.

The page reports d_c as κ = (d_c − d_n) / (d_in − d_n): 0.5 is a straight cone, below 0.5 is concave.

## Results

Scores on the fine mesh (240 × 40 cells).

| Run | θ | L_in | κ | Score |
|---|---|---|---|---|
| Case 10, the paper's best | 20.0° | 5.0 mm | 0.50 | 5.51 |
| Gradient only, θ ≥ 20° | 20.0° | 5.4 mm | 0.47 | 5.79 |
| Bayesian optimization then gradient, θ ≥ 20° | 20.0° | 11.7 mm | 0.47 | 5.83 |
| Gradient only, θ ≥ 5° | 18.9° | 5.3 mm | 0.47 | 5.80 |
| Bayesian optimization then gradient, θ ≥ 5° | 17.0° | 8.0 mm | 0.52 | 5.85 |

- The optimum agrees with the paper: a small inlet angle and a nearly straight wall.
- The four optimized designs lie on one plateau near 5.8, about 0.3 above Case 10. The Score is rough at
  about 0.03, so differences between them are not significant.
- Single-parameter sweeps reproduce the paper's trends: the Score falls with inlet angle, and a straight
  wall beats strongly concave or convex ones.
- A free-form wall outside the paper's family reaches 6.39 (run C), with a 45° wall-angle penalty.

## Known differences from the paper

- The paper reports about 5.85 for Case 10 (read from its Fig. 7); this model gives 5.51 for the same nozzle.
  Compare gains on this model's own scale, not against the paper's numbers.
- Particle drag is Stokes with Cunningham slip and the Schiller–Naumann correction, not the
  Singh et al. (2022) law the paper uses.
- At 1.2 standard L/min the solver gives about 124 kPa at the inlet; the paper's figures show about 102 kPa.
- The solver's mass-flow check degrades for wall angles above about 60°, so the paper's 70° and 80° cases are not covered.

## Reproducing

Install as in [README_SOLVER.md](README_SOLVER.md), then add scikit-learn for the Bayesian optimization:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]" scikit-learn
```

Every script takes a data directory as its first argument; it reads earlier outputs from it and writes its own there.
Run from the repository root with `studies` on the Python path:

```bash
export PYTHONPATH=studies
OUT=studies/results
python studies/sweep.py $OUT                 # one-parameter sweeps around Case 10
python studies/run_D.py $OUT paper 20        # gradient only, θ ≥ 20°  (use: low 5 for θ ≥ 5°)
python studies/run_BO.py $OUT 20 40          # Bayesian optimization then gradient, θ ≥ 20° (arguments: initial designs, BO steps)
python studies/run_BO2.py $OUT 0 52 5 low    # continue the search with θ ≥ 5° (extra arguments: lower bound in degrees, tag)
python studies/verify_D.py $OUT              # fine-mesh checks (also verify_BO.py, verify_low.py)
python studies/run_C.py $OUT                 # free-form wall
```

The runs also write flow states as `.npy` files into the data directory. These are not committed (about 200 MB);
`run_BO2.py`, the `verify_*.py` scripts and the `dump_*.py` scripts need them, so run the corresponding
optimization first. The `dump_*.py` scripts export the page's JSON files.

## Results page

[page/index.html](page/index.html) shows the optimization problem, an animation of the flow field and particle
trajectories through each run, the global search, and the checks against the paper. It loads JSON files, so serve it locally:

```bash
python -m http.server -d page 8000    # then open http://localhost:8000
```

## Reference

L. Li, M. E. Relling, S. Islam, Y. Y. Knobloch, S. M. Eilts, B. A. Olson, C. J. Hogan Jr., T. Tamadate,
"Optimization of nozzle geometry for virtual impaction across more than one decade in particle size,"
*Journal of Aerosol Science* 184 (2025) 106516. https://doi.org/10.1016/j.jaerosci.2024.106516
