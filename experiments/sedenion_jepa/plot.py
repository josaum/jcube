"""Draw the selected-arm latent and next-token comparisons."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sed11.common import ROOT

OUT = ROOT / "deliverables/Sed14"


def main():
    result = json.loads((OUT / "results.json").read_text())
    labels = [
        "32D ordered",
        "Two 16D products",
        "32D random signs",
        "No keys",
        "JCube real MLP",
        "Sequence-change loss",
    ]
    arms = ["ordered", "split", "random", "static", "mlp", "temporal"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), gridspec_kw={"wspace": 0.38})
    fig.patch.set_facecolor("#ffffff")
    fig.text(0.08, 0.94, "JCUBE  /  SED14", color="#007b6c", weight="bold", size=10)
    fig.text(
        0.08, 0.875, "Better latent reconstruction, higher next-token loss", size=19, weight="bold", color="#152b3c"
    )
    fig.text(
        0.08,
        0.825,
        "192 new chat turns   •   Compared with frozen Sed10   •   Paired 95% intervals",
        size=10,
        color="#44596a",
    )
    for ax, panel in zip(axes, ("latent", "language"), strict=True):
        for i, arm in enumerate(arms):
            if panel == "latent":
                key = f"{arm}-selected_vs_base" if arm in ("ordered", "split", "random", "static") else f"{arm}_vs_base"
                record = result["E"]["paired"][key]
                scale = 1000
            else:
                record = result["language"]["paired"][f"{arm}_vs_base_nll"]
                scale = 1000
            mean = record["mean"] * scale
            low, high = [x * scale for x in record["ci95"]]
            color = "#007b6c" if arm == "temporal" else "#355aa8"
            ax.errorbar(
                mean,
                i,
                xerr=[[mean - low], [high - mean]],
                fmt="o",
                color=color,
                capsize=3,
                elinewidth=1.4,
                markersize=5,
            )
        ax.axvline(0, color="#8495a3", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", colors="#52697b")
        ax.grid(axis="x", color="#e1e8ec")
        ax.set_axisbelow(True)
        if panel == "latent":
            ax.set_title("A   Hidden-state error", loc="left", weight="bold", pad=15)
            ax.set_xlabel("Change in relative squared error  (×10⁻³)\nThree matched seeds", color="#52697b", labelpad=9)
        else:
            ax.set_title("B   Reference-token NLL", loc="left", weight="bold", pad=15)
            ax.set_xlabel(
                "Change in nats per token  (×10⁻³)\nOne development-selected checkpoint", color="#52697b", labelpad=9
            )
    fig.text(
        0.08,
        0.07,
        "Negative values favor the adapter. Intervals are exploratory and unadjusted for multiple comparisons.",
        size=9,
        color="#52697b",
    )
    fig.text(
        0.08,
        0.04,
        "The sequence-change loss was added after the original protocol. WikiText was previously inspected.",
        size=9,
        color="#52697b",
    )
    fig.subplots_adjust(left=0.20, right=0.97, top=0.74, bottom=0.20)
    fig.savefig(OUT / "comparison.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(OUT / "comparison.pdf", bbox_inches="tight", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
