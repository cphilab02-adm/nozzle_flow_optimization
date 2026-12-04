"""Plot the structured axisymmetric mesh for the paper's Case 10 ("long inlet") nozzle.

Run:  python examples/00_mesh.py      ->  examples/output/case10_mesh.png
"""

from pathlib import Path

import matplotlib.pyplot as plt

import nozzle_opt  # noqa: F401  (enables float64)
from nozzle_opt.geometry import PAPER_CASE_10, cone_nozzle_wall, nozzle_axial_nodes
from nozzle_opt.mesh import make_mesh


def plot_grid(ax, mesh, scale=1e3):
    """Draw every grid line; scale converts metres to mm."""
    z, r = mesh.node[..., 0] * scale, mesh.node[..., 1] * scale
    ax.plot(z, r, "k-", lw=0.3)        # lines of constant i
    ax.plot(z.T, r.T, "k-", lw=0.3)    # lines of constant j
    ax.set_aspect("equal")
    ax.set_xlabel("z [mm]  (flow →)")
    ax.set_ylabel("r [mm]")


def main():
    nozzle = PAPER_CASE_10
    z = nozzle_axial_nodes(nozzle, n_converging=60, n_throat=40, size_ratio=0.15)
    mesh = make_mesh(z, cone_nozzle_wall(z, *nozzle), n_radial=24, beta=2.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    plot_grid(ax1, mesh)
    ax1.set_title(f"Case 10 (straight cone), {mesh.shape[0]} x {mesh.shape[1]} cells")
    plot_grid(ax2, mesh)
    ax2.set_xlim(4.0, 6.0)
    ax2.set_ylim(0.0, 0.6)
    ax2.set_title("Zoom: throat corner at z = L_in = 5 mm")
    fig.tight_layout()

    out = Path(__file__).parent / "output"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "case10_mesh.png", dpi=150)
    print(f"wrote {out / 'case10_mesh.png'}")


if __name__ == "__main__":
    main()
