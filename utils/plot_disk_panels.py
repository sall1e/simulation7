"""Plot the rim-wake disk panels and collocation points.

Run from the repository root: python utils/plot_disk_panels.py
Use --resolution and --nphi to match a different rim-wake simulation.
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import numpy as np

# Allow the script to be run directly from any working directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rim_induction import DiskPanels


def plot_disk(resolution, nphi, output):
    """Save a face-on view of the disk in its local y-z plane."""
    if resolution < 4 or nphi < 8:
        raise ValueError("use at least 4 radial panels and 8 azimuthal sectors")

    phi = 2*np.pi*np.arange(nphi)/nphi
    disk = DiskPanels(resolution, phi)
    # positions and dl describe the actual straight segments used by the solver.
    starts = disk.positions[..., 1:] - disk.dl[..., 1:]/2
    ends = disk.positions[..., 1:] + disk.dl[..., 1:]/2
    segments = np.stack((starts, ends), axis=-2).reshape(-1, 2, 2)
    points = disk.targets.reshape(-1, 3)

    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    ax.add_patch(Circle((0, 0), 0.5, facecolor="#eaf2f8", edgecolor="none"))
    ax.add_collection(LineCollection(segments, colors="#426580", linewidths=0.65))
    ax.scatter(points[:, 1], points[:, 2], s=12, color="#d34232",
               label=f"Collocation points ({len(points)})", zorder=3)
    ax.set(xlim=(-0.55, 0.55), ylim=(-0.55, 0.55), xlabel="y / D", ylabel="z / D",
           title=f"Rim-wake disk: {resolution} radial divisions × {nphi} sectors")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=12, help="radial divisions (default: 12)")
    parser.add_argument("--nphi", type=int, default=32, help="azimuthal sectors (default: 32)")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "disk_panels.png",
                        help="output image path (default: results/disk_panels.png)")
    args = parser.parse_args()
    if args.resolution < 4 or args.nphi < 8:
        parser.error("use at least 4 radial panels and 8 azimuthal sectors")
    print(f"Saved {plot_disk(args.resolution, args.nphi, args.output)}")


if __name__ == "__main__":
    main()
