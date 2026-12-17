"""Draw the quadtree partition of a compressed matrix (lab4 report).

The script mirrors the C++ compression rule: a block becomes a leaf when the
number of its singular values greater than ``epsilon`` is smaller than
``maxrank``. Otherwise the block is split into four quadrants.

Usage examples:
    python3 lab4/tools/draw_compressed.py --epsilon 1 --maxrank 32
    python3 lab4/tools/draw_compressed.py --preset
    python3 lab4/tools/draw_compressed.py --input lab4/assets/lena_256.bmp \
        --epsilon 10 --maxrank 16 --name lena_tree
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TOOLS_DIR = Path(__file__).resolve().parent
LAB_DIR = TOOLS_DIR.parent
ROOT_DIR = LAB_DIR.parent
OUT_DIR = ROOT_DIR / "png"


def diagonal_matrix(size: int, seed: int) -> np.ndarray:
    """Deterministic diagonal matrix with entries in [0.9, 3.0]."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.9, 3.0, size)
    return np.diag(values)


def load_matrix(path: Path) -> np.ndarray:
    """Load an image and convert it to a single float grayscale channel."""
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def quadtree_leaves(matrix: np.ndarray, epsilon: float,
                    maxrank: int) -> list[tuple[int, int, int, int]]:
    """Return leaf rectangles as (row, col, height, width)."""
    leaves: list[tuple[int, int, int, int]] = []

    def visit(block: np.ndarray, row: int, col: int) -> None:
        height, width = block.shape

        if maxrank == 0 or height <= 1 or width <= 1:
            leaves.append((row, col, height, width))
            return

        if not np.any(block):
            leaves.append((row, col, height, width))
            return

        singular_values = np.linalg.svd(block, compute_uv=False)
        rank = int(np.count_nonzero(singular_values > epsilon))

        if rank < maxrank:
            leaves.append((row, col, height, width))
            return

        row_top = height // 2
        col_left = width // 2

        visit(block[:row_top, :col_left], row, col)
        visit(block[:row_top, col_left:], row, col + col_left)
        visit(block[row_top:, :col_left], row + row_top, col)
        visit(block[row_top:, col_left:], row + row_top, col + col_left)

    visit(matrix, 0, 0)
    return leaves


def draw_leaves(leaves: list[tuple[int, int, int, int]], rows: int, cols: int,
                label: str, output: Path) -> None:
    """Draw leaf borders in black on white, like lab4/drawer.png."""
    fig = plt.figure(figsize=(4.0, 4.4), dpi=200, facecolor="white")
    ax = fig.add_axes((0.04, 0.10, 0.92, 0.86))

    for row, col, height, width in leaves:
        ax.add_patch(
            Rectangle(
                (col, row),
                width,
                height,
                fill=False,
                edgecolor="black",
                linewidth=0.65,
                joinstyle="miter",
            ))

    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()

    fig.text(0.5, 0.025, label, ha="center", va="bottom", fontsize=10.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


def make_image(matrix: np.ndarray, epsilon: float, maxrank: int, name: str,
               out_dir: Path) -> Path:
    leaves = quadtree_leaves(matrix, epsilon, maxrank)
    rows, cols = matrix.shape
    label = f"epsilon={epsilon:g}, maxrank={maxrank}"
    output = out_dir / f"{name}.png"
    draw_leaves(leaves, rows, cols, label, output)
    print(f"{output}: {len(leaves)} leaves")
    return output


def generate_preset(out_dir: Path) -> None:
    matrix = diagonal_matrix(1024, seed=7)
    for maxrank in (8, 16, 32, 64):
        make_image(
            matrix,
            epsilon=1.0,
            maxrank=maxrank,
            name=f"quadtree_eps1_rank{maxrank}",
            out_dir=out_dir,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="BMP/PNG image; if omitted, use a diagonal matrix")
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--maxrank", type=int, default=32)
    parser.add_argument("--size", type=int, default=1024,
                        help="size of the generated diagonal matrix")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--name", help="output file name without extension")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--preset", action="store_true",
                        help="generate the four images used in raport.tex")
    args = parser.parse_args()

    if args.preset:
        generate_preset(args.out_dir)
        return

    if args.input is not None:
        matrix = load_matrix(args.input)
        name = args.name or args.input.stem
    else:
        matrix = diagonal_matrix(args.size, args.seed)
        name = args.name or (
            f"quadtree_eps{args.epsilon:g}_rank{args.maxrank}")

    make_image(matrix, args.epsilon, args.maxrank, name, args.out_dir)


if __name__ == "__main__":
    main()
