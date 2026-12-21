"""Plot hardware class and deployment mode of application-focused papers by stage."""

from pathlib import Path

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datasets import load_dataset

from analysis.utils import (
    COLORS,
    HF_DATASET,
    OUTPUT_DIR,
    PLOT_PARAMS,
    save_paper_figure,
)

CWD = Path(__file__).resolve().parent
ROOT = CWD.parent

plt.rcParams.update(PLOT_PARAMS)

HARDWARE_ORDER = [
    "Microcontrollers",
    "Single-board Computers",
    "Smartphones",
    "Consumer PCs",
    "Not specified",
]

STAGES = ["Prototyping", "Productization", "Deployment"]

HARDWARE_LABELS = {
    "Microcontrollers": "Microcontrollers",
    "Single-board Computers": "Single-board",
    "Smartphones": "Smartphones",
    "Consumer PCs": "Consumer PCs",
    "Not specified": "Not specified",
}

MIN_LABEL_WIDTH = 2

MODE_ORDER = ["on-device only", "both", "client only", "not specified"]

MODE_STYLE = {
    "on-device only": {
        "facecolor": COLORS["light_blue"],
        "edgecolor": COLORS["warm_blue"],
        "hatch": "//",
        "textcolor": COLORS["dark_blue"],
        "label": "On-device",
    },
    "both": {
        "facecolor": COLORS["slate_1"],
        "edgecolor": COLORS["slate_3"],
        "hatch": "",
        "textcolor": COLORS["slate_4"],
        "label": "Both",
    },
    "client only": {
        "facecolor": COLORS["light_crest"],
        "edgecolor": COLORS["crest"],
        "hatch": "\\\\",
        "textcolor": COLORS["dark_crest"],
        "label": "Client (API)",
    },
    "not specified": {
        "facecolor": "white",
        "edgecolor": COLORS["slate_3"],
        "hatch": "",
        "textcolor": COLORS["slate_4"],
        "label": "Not specified",
    },
}


def split_field(value: str | None) -> list[str]:
    if pd.isna(value):
        return []
    return [p.strip() for p in str(value).split(";") if p.strip() and p.strip() != "N/A"]


def categorize(modes: list[str]) -> str:
    local = "on-device" in modes
    remote = bool({"client", "server"} & set(modes))
    if local and remote:
        return "both"
    if local:
        return "on-device only"
    if remote:
        return "client only"
    return "not specified"


def build_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = pd.DataFrame(0, index=HARDWARE_ORDER, columns=MODE_ORDER)
    for _, row in df.iterrows():
        classes = [c for c in split_field(row["hardware_class"]) if c in HARDWARE_ORDER]
        category = categorize(split_field(row["deployment_mode"]))
        for cls in classes or ["Not specified"]:
            counts.loc[cls, category] += 1
    return counts


def plot(counts: dict[str, pd.DataFrame], sizes: dict[str, int], outpath: Path) -> None:
    fig, axes = plt.subplots(1, len(STAGES), figsize=(12, 3.8), sharey=True, sharex=True)
    labels = [HARDWARE_LABELS[h] for h in HARDWARE_ORDER]
    xmax = max(c.sum(axis=1).max() for c in counts.values())

    for ax, stage in zip(axes, STAGES):
        left = np.zeros(len(HARDWARE_ORDER))
        totals = counts[stage].sum(axis=1).to_numpy()
        for mode in MODE_ORDER:
            style = MODE_STYLE[mode]
            vals = counts[stage][mode].to_numpy()
            ax.barh(
                labels,
                np.where(vals > 0, vals, np.nan),
                left=left,
                height=0.66,
                color=style["facecolor"],
                edgecolor=style["edgecolor"],
                hatch=style["hatch"],
                linewidth=1.0,
                label=style["label"],
            )
            for j, (val, off) in enumerate(zip(vals, left)):
                if val < MIN_LABEL_WIDTH or val == totals[j]:
                    continue
                ax.text(
                    off + val / 2,
                    j,
                    f"{val}",
                    ha="center",
                    va="center",
                    fontsize=17,
                    color=style["textcolor"],
                    path_effects=[
                        patheffects.withStroke(linewidth=5, foreground=style["facecolor"])
                    ],
                )
            left += vals
        for j, total in enumerate(left):
            ax.text(total + 0.4, j, f"{int(total)}", ha="left", va="center", fontsize=17)

        ax.set_title(f"{stage} (N={sizes[stage]})", fontsize=19)
        ax.set_xlim(0, xmax * 1.15)
        ax.grid(False)

    axes[0].invert_yaxis()
    axes[1].set_xlabel("Number of papers")
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(
        handles,
        names,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=4,
    )
    save_paper_figure(fig, outpath)
    plt.close(fig)


def main() -> None:
    df = load_dataset(HF_DATASET, "deployments", split="train").to_pandas()
    counts = {stage: build_counts(df[df["status"] == stage]) for stage in STAGES}
    sizes = {stage: int((df["status"] == stage).sum()) for stage in STAGES}

    for stage in STAGES:
        print(f"{stage} (N={sizes[stage]})\n{counts[stage].to_string()}\n")

    outpath = OUTPUT_DIR / "deployment_hardware.pdf"
    plot(counts, sizes, outpath)
    print(f"Saved to {outpath}")


if __name__ == "__main__":
    main()
