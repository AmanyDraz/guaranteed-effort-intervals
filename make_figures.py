#!/usr/bin/env python3
"""Build the manuscript figures from the stored result files.

Every figure is drawn from results/, never from numbers typed by hand, so a
figure cannot drift from the table it illustrates.

    python make_figures.py

Writes into results/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 160})
DATASETS = ["China", "Desharnais", "COCOMO81", "Maxwell"]


def calibration_curve():
    """Empirical against nominal coverage, with the spread across repeats."""
    d = pd.read_csv(RES / "classical" / "calibration_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for ds in DATASETS:
        g = d[d.dataset == ds].sort_values("nominal")
        fin = np.isfinite(g.k_gmean)          # drop unsupported levels
        ax[0].errorbar(g.nominal[fin], g.coverage[fin],
                       yerr=[(g.coverage - g.cov_lo95)[fin],
                             (g.cov_hi95 - g.coverage)[fin]],
                       marker="o", capsize=3, label=ds, lw=1.2)
        ax[1].plot(g.nominal[fin], g.k_gmean[fin], marker="o", label=ds, lw=1.2)
    ax[0].plot([78, 97], [78, 97], "k--", lw=1, label="perfect calibration")
    ax[0].set_xlabel("nominal coverage (%)")
    ax[0].set_ylabel("empirical coverage (%)")
    ax[0].set_title("Calibration")
    ax[1].set_xlabel("nominal coverage (%)")
    ax[1].set_ylabel("interval factor $k$")
    ax[1].set_title("The price of confidence")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_calibration.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig_calibration.png")


def leakage():
    """What one target-derived column does to accuracy and to interval width."""
    d = pd.read_csv(RES / "classical" / "leakage_ablation.csv")
    labels = ["clean", "+N_effort\nonly", "+productivity\nratios only", "all five\ncolumns"]
    x = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    c = ["tab:blue"] + ["tab:red"] * 3
    ax[0].bar(x, d.k, 0.6, color=c, edgecolor="k", lw=0.4)
    ax[0].set_ylabel("interval factor $k$ at 90% coverage")
    ax[0].set_title("Interval factor at 90% coverage")
    ax[1].bar(x, d.Pred25, 0.6, color=c, edgecolor="k", lw=0.4)
    ax[1].set_ylabel("Pred(25) (%)")
    ax[1].set_title("The accuracy it appears to buy")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labels, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_leakage.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig_leakage.png")


def subgroup():
    """Coverage within project-size terciles, marginal calibration."""
    d = pd.read_csv(RES / "classical" / "subgroup_coverage.csv")
    d = d[d.scheme == "marginal"] if "scheme" in d.columns else d
    x = np.arange(len(d)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (col, lab) in enumerate([("band1", "smallest third"),
                                    ("band2", "middle third"),
                                    ("band3", "largest third")]):
        ax.bar(x + (i - 1) * w, d[col], w, label=lab, edgecolor="k", lw=0.4)
    ax.axhline(90, ls="--", c="k", lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels(d.dataset)
    ax.set_ylim(80, 100)
    ax.set_ylabel("empirical coverage (%)")
    ax.set_title("Coverage is lowest on the largest projects, on every dataset")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_subgroup.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig_subgroup.png")


def gamma_sweep():
    """Coverage and width against the adaptation rate, with the floor binding."""
    d = pd.read_csv(RES / "adaptive" / "aci_sip_gammasweep.csv")
    d = d[(d.arm == "model+expert") & (d.method.str.startswith("aci g="))].copy()
    d["g"] = d.method.str.extract(r"g=([\d.]+)").astype(float)
    d = d.sort_values("g")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(d.g, d.coverage, marker="o", lw=1.4)
    ax[0].axhline(90, ls="--", c="k", lw=1.2)
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"adaptation rate $\gamma$")
    ax[0].set_ylabel("empirical coverage (%)")
    ax[0].set_title("Coverage against adaptation rate")
    ax2 = ax[1]
    ax2.plot(d.g, d.k_gmean, marker="o", lw=1.4, label="interval factor $k$")
    ax2.set_xscale("log"); ax2.set_xlabel(r"adaptation rate $\gamma$")
    ax2.set_ylabel("interval factor $k$")
    ax3 = ax2.twinx()
    ax3.bar(d.g, d.frac_at_floor * 100, width=d.g * 0.4, alpha=0.35,
            color="tab:red", label=r"steps with $\alpha$ at its floor")
    ax3.set_ylabel(r"steps with $\alpha$ at its floor (%)")
    ax3.grid(False)
    lines = ax2.get_lines() + [ax3.patches[0]]
    ax2.legend(lines, ["interval factor $k$", r"$\alpha$ at floor"], fontsize=7)
    ax2.set_title("Width, and where the floor starts to bind")
    fig.tight_layout()
    fig.savefig(OUT / "fig_gamma.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig_gamma.png")


def pipeline():
    """Overview of the study design, drawn for the opening of the methodology."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(9.2, 7.2))
    ax.set_xlim(-9, 100); ax.set_ylim(0, 108); ax.axis("off"); ax.grid(False)

    GREY = "#3a3a3a"
    L, R, W = 8, 52.5, 39.5          # left column, right column, width
    def box(x, y, w, h, title, body, fs=7.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.55,rounding_size=1.1",
                     linewidth=0.9, edgecolor=GREY, facecolor="white", zorder=3))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=fs + 1.0, fontweight="bold", color="black", zorder=4)
        ax.text(x + w / 2, y + h - 7.4, body, ha="center", va="top",
                fontsize=fs, color=GREY, linespacing=1.5, zorder=4)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=10, linewidth=0.85, color=GREY,
                     linestyle=ls, shrinkA=0, shrinkB=0, zorder=2))

    def stage(y, n, label):
        ax.text(-7.5, y + 1.8, n, fontsize=8.6, fontweight="bold",
                color=GREY, ha="left", va="center")
        ax.text(-7.5, y - 2.4, label, fontsize=6.2, color=GREY,
                ha="left", va="center")

    H = 15.5                          # box height
    ROWS = [90, 71, 52, 33, 14]       # bottom edge of each row
    GAP = 3.5                         # vertical gap for arrows

    # 1. data and exclusions
    stage(ROWS[0] + H / 2, "1", "data")
    box(L, ROWS[0], W, H, "Eight datasets",
        "China, Desharnais, COCOMO81, Maxwell\n"
        "SiP 10,266 tasks   Huijgens 492 projects\n"
        "SEERA 120 projects   CESAW 60,284 tasks")
    box(R, ROWS[0], W, H, "Exclusions declared in advance",
        "target-derived columns in China\n"
        "post-completion attributes in Huijgens\n"
        "duplicated task rows in SiP")
    arrow(L + W, ROWS[0] + H / 2, R, ROWS[0] + H / 2)

    # 2. preprocessing, full width
    stage(ROWS[1] + H / 2, "2", "preprocessing")
    box(L, ROWS[1], R + W - L, H, "Fitted inside each split and each fold",
        "median imputation   |   one-hot encoding   |   standardization where the learner requires it\n"
        "target transformed to log(y), so the interval is multiplicative in the original units\n"
        "no transformer is fitted on a calibration or test row")
    arrow(R + W / 2, ROWS[0], R + W / 2, ROWS[1] + H + GAP - 3.5)

    # 3. learner and construction
    stage(ROWS[2] + H / 2, "3", "modelling")
    box(L, ROWS[2], W, H, "Base learner",
        "Random Forest   XGBoost\nGradient Boosting   SVR-RBF\n"
        "and, where recorded, the human estimate")
    box(R, ROWS[2], W, H, "Interval construction",
        "split conformal   cross-conformal   CV+   CQR\n"
        "nonconformity score |log y \u2212 f(x)|\n"
        "interval \u0177 \u00D7 [1/k, k],  k = exp(q)")
    arrow(L + W / 2, ROWS[1], L + W / 2, ROWS[2] + H)
    arrow(L + W, ROWS[2] + H / 2, R, ROWS[2] + H / 2)

    # 4. protocols
    stage(ROWS[3] + H / 2, "4", "evaluation design")
    box(L, ROWS[3], W, H, "Split protocol",
        "random shuffle   |   grouped by project\n"
        "grouped by organization\n"
        "temporal, oldest 75% for fitting")
    box(R, ROWS[3], W, H, "Calibration window",
        "drawn at random from the fitting period,\n"
        "or from its most recent quarter\n"
        "minimum size m \u2265 \u23081/\u03B1\u2309 \u2212 1 enforced")
    arrow(L + W / 2, ROWS[2], L + W / 2, ROWS[3] + H)
    arrow(R + W / 2, ROWS[2], R + W / 2, ROWS[3] + H)

    # 5. measurement and the shift branch
    stage(ROWS[4] + H / 2, "5", "measurement")
    box(L, ROWS[4], W, H, "What is measured",
        "empirical coverage against nominal\n"
        "interval factor k and Winkler score\n"
        "MAE, MMRE, Pred(25) for comparability")
    box(R, ROWS[4], W, H, "If coverage is not retained",
        "adaptive conformal inference,\n"
        "\u03B1 updated online, clamped at 1/(m+1)\n"
        "assessed empirically, not assumed")
    arrow(L + W / 2, ROWS[3], L + W / 2, ROWS[4] + H)
    arrow(L + W, ROWS[4] + H / 2, R, ROWS[4] + H / 2, ls=(0, (3.5, 2.5)))

    # part brackets
    for y0, y1, label in [(ROWS[2], ROWS[1] + H, "Part I\nconstruction"),
                          (ROWS[4], ROWS[3] + H, "Part II\ndeployment")]:
        ax.plot([96.5, 96.5], [y0, y1], color=GREY, lw=0.8)
        ax.plot([96.0, 96.5], [y0, y0], color=GREY, lw=0.8)
        ax.plot([96.0, 96.5], [y1, y1], color=GREY, lw=0.8)
        ax.text(97.4, (y0 + y1) / 2, label, rotation=90, fontsize=7.0,
                color=GREY, ha="left", va="center", linespacing=1.4)

    ax.text(45.5, 8.0,
            "The dashed step is taken only where empirical coverage falls short of the nominal level.",
            ha="center", fontsize=6.8, color=GREY, style="italic")

    fig.savefig(OUT / "fig_pipeline.png", bbox_inches="tight")
    plt.close(fig)
    print("  fig_pipeline.png")


if __name__ == "__main__":
    print("writing figures to results/figures/")
    pipeline()
    calibration_curve()
    leakage()
    subgroup()
    gamma_sweep()
    print("done")
