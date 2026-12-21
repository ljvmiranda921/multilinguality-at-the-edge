"""Plot the venue-tier distribution of methods and application-focused papers."""

from pathlib import Path

import matplotlib.pyplot as plt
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

TIER_ORDER = [
    "Top-tier (A*)",
    "Conferences",
    "Journals",
    "Workshops",
    "Regional",
    "Preprint",
    "Grey lit.",
]

CORE_ASTAR = [
    "annual meeting of the association",
    "empirical methods",
    "neural information processing",
    "learning representations",
    "international conference on machine learning",
    "aaai conference",
    "human factors in computing",
]

CORE_RANKED = [
    "acm on human-computer",
    "north american chapter",
    "international conference on computational linguistics",
    "language resources and evaluation",
    "european chapter",
    "asia-pacific chapter",
    "interspeech",
    "artificial intelligence in education",
    "technology enhanced learning",
    "sigaccess",
    "machine translation in the americas",
    "machine translation summit",
    "computational intelligence and communication",
]

LANGUAGE_SCOPED = [
    "africanlp",
    "african natural language",
    "wanlp",
    "arabic natural language",
    "abjadnlp",
    "arabic script",
    "pacific asia",
    "nordic",
    "baltic",
    "clic-it",
    "italian conference",
    "international conference on natural language processing",
]

JOURNALS = [
    "nature",
    "plos",
    "ieee",
    "information processing & management",
    "journal of medical internet research",
]
PREPRINT = ["social science research network"]

STAGES = ["Prototyping", "Productization", "Deployment"]

APPLICATION_COLORS = {
    "facecolor": COLORS["light_crest"],
    "edgecolor": COLORS["crest"],
}

STYLE = {
    "Methods": {
        "facecolor": COLORS["light_blue"],
        "edgecolor": COLORS["warm_blue"],
        "hatch": "//",
    },
    "Prototyping": {**APPLICATION_COLORS, "hatch": ""},
    "Productization": {**APPLICATION_COLORS, "hatch": "\\\\"},
    "Deployment": {**APPLICATION_COLORS, "hatch": "xx"},
}

def classify_venue(venue: str) -> str:
    s = str(venue).strip().lower()
    if s.startswith("arxiv") or any(k in s for k in PREPRINT):
        return "Preprint"
    if any(k in s for k in LANGUAGE_SCOPED):
        return "Regional"
    if any(k in s for k in CORE_RANKED):
        return "Conferences"
    if "workshop" in s:
        return "Workshops"
    if any(k in s for k in JOURNALS):
        return "Journals"
    if any(k in s for k in CORE_ASTAR):
        return "Top-tier (A*)"
    return "Grey lit."


def load_counts() -> pd.DataFrame:
    methods = load_dataset(HF_DATASET, "general", split="train").to_pandas()
    app = load_dataset(HF_DATASET, "deployments", split="train").to_pandas()

    groups = {"Methods": methods}
    groups.update({stage: app[app["status"] == stage] for stage in STAGES})
    counts = {
        name: df["venue"].map(classify_venue).value_counts()
        for name, df in groups.items()
    }
    return pd.DataFrame(counts).reindex(TIER_ORDER).fillna(0).astype(int)


def plot(df: pd.DataFrame, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    offset = 0.235

    for names, shift in [(["Methods"], -offset), (STAGES, offset)]:
        positions = [i + shift for i in range(len(df))]
        total = df[names].to_numpy().sum()
        left = pd.Series(0.0, index=df.index)
        for name in names:
            pct = df[name] / total * 100
            ax.barh(
                positions,
                pct.where(pct > 0),
                left=left,
                height=0.45,
                linewidth=1.3,
                label=f"{name} (N={df[name].sum()})",
                zorder=3,
                **STYLE[name],
            )
            left += pct
        for pos, pct, n in zip(positions, left, df[names].sum(axis=1)):
            if n == 0:
                continue
            ax.text(
                pct + 1.2,
                pos,
                f"{pct:.1f}\\% ({n})",
                ha="left",
                va="center",
                fontsize=15,
                color=COLORS["slate_4"],
                zorder=4,
            )

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index)
    ax.set_ylim(len(df) - 0.5, -0.5)
    ax.set_xlim(0, 66)
    ax.set_xlabel("Percentage of papers (\\%)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.16),
        ncol=2,
    )
    ax.grid(False)
    fig.tight_layout()
    save_paper_figure(fig, outpath)
    plt.close(fig)


def main() -> None:
    df = load_counts()
    print(df.to_string())
    outpath = OUTPUT_DIR / "venue_tiers.pdf"
    plot(df, outpath)
    print(f"\nSaved to {outpath}")


if __name__ == "__main__":
    main()
