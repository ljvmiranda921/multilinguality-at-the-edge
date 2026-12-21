import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from mpl_chord_diagram import chord_diagram

from analysis.utils import (
    COLORS,
    HF_DATASET,
    OUTPUT_DIR,
    PLOT_PARAMS,
    save_paper_figure,
    WEB_COLORS,
    WEB_FIGURES_DIR,
    WEB_PLOT_PARAMS,
)

CWD = Path(__file__).resolve().parent
ROOT = CWD.parent

plt.rcParams.update(PLOT_PARAMS)

SECTOR_ORDER = ["Academia", "Industry", "Research\ncollective", "Government"]

SECTOR_COLORS = [
    COLORS["warm_blue"],
    COLORS["crest"],
    COLORS["warm_purple"],
    COLORS["warm_green"],
]


def build_collaboration_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build a symmetric matrix of cross-sector collaboration counts."""
    labels = ["Academia", "Industry", "Research collective", "Government"]
    n = len(labels)
    matrix = np.zeros((n, n), dtype=float)
    idx = {s: i for i, s in enumerate(labels)}

    for _, row in df.iterrows():
        types = [
            t.strip() for t in str(row["affiliation_types"]).split(";") if t.strip()
        ]
        unique_types = [t for t in set(types) if t in idx]
        for t in unique_types:
            matrix[idx[t], idx[t]] += 1
        for a, b in combinations(sorted(unique_types), 2):
            matrix[idx[a], idx[b]] += 1
            matrix[idx[b], idx[a]] += 1

    return matrix


def _annotate_arc_totals(ax, matrix, label_radius=1.18, fontsize=14, color="#35302E"):
    """Place per-sector totals at each arc midpoint, matching mpl-chord's
    sort='size' / start_at=90 layout (descending by row sum, clockwise)."""
    totals = matrix.sum(axis=1)
    grand_total = totals.sum()
    pad_deg = 2
    available = 360 - pad_deg * len(totals)
    order = np.argsort(-totals)
    spans = (totals / grand_total) * available

    angle = 90  # start_at=90
    for idx in order:
        span = spans[idx]
        mid = angle + span / 2
        a = np.radians(mid)
        x = label_radius * np.cos(a)
        y = label_radius * np.sin(a)
        ax.text(
            x,
            y,
            str(int(totals[idx])),
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=color,
            zorder=10,
        )
        angle += span + pad_deg


VALUE_LABELS = [
    # --- self-counts (inside each sector's arc) ---
    {"x": -0.66, "y": 0.25, "pair": (0, 0)},  # Academia self
    {"x": -0.02, "y": -0.67, "pair": (1, 1)},  # Industry self
    {"x": 0.67, "y": 0.20, "pair": (2, 2)},  # Research collective self
    {"x": 0.16, "y": 0.69, "pair": (3, 3)},  # Government self
    # --- cross-counts (on the connecting ribbon) ---
    {"x": -0.24, "y": 0.13, "pair": (0, 1)},  # Academia–Industry
    {"x": -0.04, "y": 0.35, "pair": (0, 2)},  # Academia–Research collective
    {"x": 0.19, "y": 0.34, "pair": (0, 3)},  # Academia–Government
    {"x": 0.08, "y": -0.155, "pair": (1, 2)},  # Industry–Research collective
    {"x": -0.49, "y": -0.105, "pair": (1, 3)},  # Industry–Government
    {"x": 0.23, "y": 0.18, "pair": (2, 3)},  # Research collective–Government
]


def _annotate_chord_values(ax, matrix: np.ndarray) -> None:
    """Place the counts from the matrix at the VALUE_LABELS coordinates."""
    for lab in VALUE_LABELS:
        ax.text(
            lab["x"],
            lab["y"],
            str(int(matrix[lab["pair"]])),
            ha="center",
            va="center",
            fontsize=22,
            color=COLORS["slate_4"],
            zorder=11,
        )


def plot_chord(matrix: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))

    totals = matrix.sum(axis=1).astype(int)
    names_with_totals = [f"{name} ({totals[i]})" for i, name in enumerate(SECTOR_ORDER)]

    chord_diagram(
        matrix,
        ax=ax,
        names=names_with_totals,
        colors=SECTOR_COLORS,
        fontsize=24,
        use_gradient=True,
        sort="size",
        rotate_names=False,
        alpha=0.6,
        start_at=90,
    )

    # total_per_sector = matrix.sum(axis=1)
    # grand_total = total_per_sector.sum()
    # pad_deg = 2
    # total_pad = pad_deg * len(SECTOR_ORDER)
    # available = 360 - total_pad

    # order = np.argsort(-total_per_sector)
    # spans = (total_per_sector / grand_total) * available

    # angle = 90  # start_at=90
    # arc_mids = {}
    # for idx in order:
    #     span = spans[idx]
    #     mid = angle + span / 2
    #     arc_mids[idx] = mid
    #     angle += span + pad_deg

    # label_r = 1.28
    # for idx, mid_deg in arc_mids.items():
    #     a = np.radians(mid_deg)
    #     x = label_r * np.cos(a)
    #     y = label_r * np.sin(a)
    #     count = int(total_per_sector[idx])
    #     ax.text(
    #         x, y, str(count),
    #         ha="center", va="center",
    #         fontsize=20, color="black", fontweight="bold",
    #         zorder=10,
    #     )

    from matplotlib.colors import to_rgb
    from matplotlib.patches import Wedge

    for patch in ax.patches:
        if isinstance(patch, Wedge):
            fc = patch.get_facecolor()
            if hasattr(fc, "__len__") and len(fc) >= 3:
                r, g, b = to_rgb(fc[:3])
                darker = (r * 0.65, g * 0.65, b * 0.65)
                patch.set_edgecolor(darker)
                patch.set_linewidth(0.8)

    _annotate_chord_values(ax, matrix)

    fig.tight_layout()
    save_paper_figure(fig, OUTPUT_DIR / "collaboration_sectors.pdf")
    plt.close(fig)
    print(f"Saved to {OUTPUT_DIR / 'collaboration_sectors.pdf'}")


WEB_SECTOR_COLORS = [
    WEB_COLORS["accent"],  # Academia
    WEB_COLORS["warm"],  # Industry
    WEB_COLORS["cool"],  # Research collective
    WEB_COLORS["muted"],  # Government
]


def plot_chord_web(matrix: np.ndarray, outpath: Path) -> None:
    totals = matrix.sum(axis=1).astype(int)
    names_with_totals = [f"{name} ({totals[i]})" for i, name in enumerate(SECTOR_ORDER)]

    with plt.rc_context(WEB_PLOT_PARAMS):
        fig, ax = plt.subplots(figsize=(7, 7))

        chord_diagram(
            matrix,
            ax=ax,
            names=names_with_totals,
            colors=WEB_SECTOR_COLORS,
            fontsize=14,
            use_gradient=True,
            sort="size",
            rotate_names=False,
            alpha=0.65,
            start_at=90,
        )

        from matplotlib.colors import to_rgb
        from matplotlib.patches import Wedge

        for patch in ax.patches:
            if isinstance(patch, Wedge):
                fc = patch.get_facecolor()
                if hasattr(fc, "__len__") and len(fc) >= 3:
                    r, g, b = to_rgb(fc[:3])
                    patch.set_edgecolor((r * 0.65, g * 0.65, b * 0.65))
                    patch.set_linewidth(0.8)

        fig.tight_layout()
        fig.savefig(outpath, bbox_inches="tight", transparent=True)
        plt.close(fig)
        print(f"Saved to {outpath}")


def main(export_to_web: bool = False):
    df = load_dataset(HF_DATASET, "deployments", split="train").to_pandas()
    df = df[df["status"].isin(["Productization", "Deployment"])]
    print(f"Loaded: {len(df)} papers")

    matrix = build_collaboration_matrix(df)

    print("\nCollaboration matrix:")
    labels = ["Academia", "Industry", "Research collective", "Government"]
    print(f"{'':>25s}", end="")
    for s in labels:
        print(f"{s:>22s}", end="")
    print()
    for i, s in enumerate(labels):
        print(f"{s:>25s}", end="")
        for j in range(len(labels)):
            print(f"{matrix[i, j]:>22.0f}", end="")
        print()

    plot_chord(matrix)

    if export_to_web:
        plot_chord_web(matrix, WEB_FIGURES_DIR / "collaboration_sectors.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export_to_web",
        action="store_true",
        help="Also export an SVG to docs/assets/figures/.",
    )
    args = parser.parse_args()
    main(export_to_web=args.export_to_web)
