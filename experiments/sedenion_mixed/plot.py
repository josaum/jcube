"""Plot domain-specific latent error and language loss after selection."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import OUT


def main():
    r = json.loads((OUT / "results.json").read_text())
    mlp = json.loads((OUT / "mlp-exploratory.json").read_text())
    tops = ("ordered", "split", "random", "static", "mlp")
    labels = {
        "ordered": "32D ordered",
        "split": "Two 16D products",
        "random": "Random signs",
        "static": "No keys",
        "mlp": "JCube MLP †",
    }
    chosen = r["decision"]["selected"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), gridspec_kw={"hspace": 0.5, "wspace": 0.4})
    fig.patch.set_facecolor("white")
    fig.text(0.06, 0.96, "SED15  /  MIXED-DOMAIN LATENT RESEARCH", color="#007b6c", weight="bold", size=10)
    fig.text(0.06, 0.905, "What changed on held-out chat and prose?", color="#172e40", size=19, weight="bold")
    fig.text(
        0.06,
        0.865,
        "Difference from frozen Sed10   •   Paired 95% bootstrap intervals   •   Lower is better",
        color="#506779",
        size=10,
    )
    for row, (group, title) in enumerate((("chat_F", "Chat"), ("wiki_test", "Prose"))):
        base = r[group]["latent"]["models"]["base"]["mean"]
        for col, kind in enumerate(("latent", "language")):
            ax = axes[row, col]
            for i, top in enumerate(tops):
                if top == "mlp":
                    rec = (
                        mlp[group]["latent_paired"]["mlp_vs_base"]
                        if kind == "latent"
                        else mlp[group]["language_paired"]["mlp_vs_base_nll"]
                    )
                else:
                    rec = (
                        r[group]["latent"]["paired"][f"{top}-chosen_vs_base"]
                        if kind == "latent"
                        else r[group]["language"]["paired"][f"{top}_vs_base_nll"]
                    )
                factor = 100 / base if kind == "latent" else 1000
                mean = rec["mean"] * factor
                low, high = (v * factor for v in rec["ci95"])
                color = "#b96723" if top == "mlp" else "#007b6c" if chosen == top else "#385cac"
                ax.errorbar(
                    mean,
                    i,
                    xerr=[[mean - low], [high - mean]],
                    fmt="o",
                    color=color,
                    capsize=3,
                    elinewidth=1.3,
                    markersize=5,
                )
            ax.axvline(0, linestyle="--", color="#899ba8", linewidth=1)
            ax.set_yticks(range(len(tops)), [labels[k] + ("  *" if chosen == k else "") for k in tops])
            ax.invert_yaxis()
            ax.tick_params(axis="y", length=0, pad=8)
            ax.tick_params(axis="x", colors="#506779")
            ax.grid(axis="x", color="#e2e9ee")
            ax.set_axisbelow(True)
            ax.set_title(
                f"{title} · {'latent error' if kind == 'latent' else 'next-token NLL'}", loc="left", weight="bold"
            )
            ax.set_xlabel(
                "% change in state error, five seeds"
                if kind == "latent"
                else "Change in NLL, ×10⁻³ nats, one checkpoint",
                color="#506779",
                labelpad=7,
            )
    fig.text(
        0.06,
        0.035,
        "* Selected adapter. † MLP control added after test inspection. Secondary intervals are unadjusted.",
        color="#506779",
        size=9,
    )
    fig.text(
        0.06,
        0.012,
        "Prose titles use a boundary heuristic. Reference-prefix results do not guarantee generation quality.",
        color="#506779",
        size=9,
    )
    fig.subplots_adjust(left=0.20, right=0.97, top=0.79, bottom=0.11)
    fig.savefig(OUT / "comparison.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "comparison.pdf", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
