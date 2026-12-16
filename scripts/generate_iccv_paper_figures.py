"""Generate publication-grade vector PDF (and optional 600-DPI PNG) figures for the ICCV CS2-TF manuscript.

All numeric values are strictly bound to the verified 309-cell evidence ledger.
Uses Okabe-Ito high-contrast palette on white with redundant markers/linestyles/hatching,
embedded TrueType fonts (pdf.fonttype=42), constrained layout, and zero dollar-sign mathtext.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OKABE_BLUE = "#0072B2"
OKABE_VERMIL = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_PURPLE = "#CC79A7"
OKABE_BLACK = "#000000"


def _apply_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, stem: str, pdf_dir: Path, png_dir: Path | None) -> None:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_dir / f"{stem}.pdf", format="pdf", facecolor="white")
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / f"{stem}.png", format="png", dpi=600, facecolor="white")
    plt.close(fig)


def plot_fig1_positivity_cliff(pdf_dir: Path, png_dir: Path | None) -> None:
    rhos = [0.00, 0.25, 0.50, 0.75, 0.90, 1.00]
    data = {
        "(a) CLIP-B/16 (CrisisMMD, Seed 11, Z-Split)": {
            "CS²-TF (Ours, 0% D_cal)": [43.53, 43.17, 42.57, 42.20, 40.31, 38.64],
            "GDA-CLIP* (KS, 100% D_cal)": [42.00, 42.41, 43.07, 40.72, 42.28, 6.08],
            "GDA-CLIP* (OAS, 100% D_cal)": [38.52, 38.32, 40.27, 38.24, 37.91, 4.84],
            "SimpleCIL / NCM (0% D_cal)": [34.73, 34.76, 34.74, 34.51, 34.72, 5.02],
            "drop_ours": "-1.67 pp",
            "drop_gda": "-36.20 pp cliff",
        },
        "(b) CLIP-L/14 (CrisisMMD, Seed 11, Z-Split)": {
            "CS²-TF (Ours, 0% D_cal)": [44.38, 43.94, 43.69, 42.60, 41.08, 37.95],
            "GDA-CLIP* (KS, 100% D_cal)": [39.67, 39.67, 39.84, 39.54, 38.10, 5.57],
            "GDA-CLIP* (OAS, 100% D_cal)": [38.12, 37.74, 37.21, 36.52, 35.27, 11.57],
            "SimpleCIL / NCM (0% D_cal)": [35.23, 35.27, 35.25, 35.29, 34.81, 5.27],
            "drop_ours": "-3.13 pp",
            "drop_gda": "-32.53 pp cliff",
        },
    }
    styles = [
        ("CS²-TF (Ours, 0% D_cal)", OKABE_BLUE, "-", "o", 2.1),
        ("GDA-CLIP* (KS, 100% D_cal)", OKABE_VERMIL, "--", "s", 1.8),
        ("GDA-CLIP* (OAS, 100% D_cal)", OKABE_PURPLE, "-.", "^", 1.6),
        ("SimpleCIL / NCM (0% D_cal)", OKABE_BLACK, ":", "D", 1.5),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True, layout="constrained")
    for ax, (title, vals) in zip(axes, data.items()):
        ax.axvspan(0.90, 1.02, color="#FDE8E8", alpha=0.65, zorder=0)
        for label, col, ls, mk, lw in styles:
            ax.plot(rhos, vals[label], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, label=label)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Missingness Severity ρ")
        ax.set_xticks(rhos)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(0, 50)
        y_ours = vals["CS²-TF (Ours, 0% D_cal)"][-1]
        y_gda = vals["GDA-CLIP* (KS, 100% D_cal)"][-1]
        ax.annotate(
            vals["drop_ours"],
            xy=(1.0, y_ours),
            xytext=(0.58, 45.8),
            fontsize=6.8,
            fontweight="bold",
            color=OKABE_BLUE,
            arrowprops={"arrowstyle": "->", "color": OKABE_BLUE, "lw": 0.9},
        )
        ax.annotate(
            vals["drop_gda"],
            xy=(1.0, y_gda),
            xytext=(0.48, 17.5),
            fontsize=6.8,
            fontweight="bold",
            color=OKABE_VERMIL,
            arrowprops={"arrowstyle": "->", "color": OKABE_VERMIL, "lw": 0.9},
        )
        ax.text(0.96, 46.8, "n_m,y=0", ha="center", va="top", fontsize=6.2, color="#8B0000", fontweight="bold")

    axes[0].set_ylabel("Paired Macro-F1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, edgecolor="#CCCCCC")
    _save_fig(fig, "fig1_positivity_cliff", pdf_dir, png_dir)


def plot_fig2_ablation_ladder(pdf_dir: Path, png_dir: Path | None) -> None:
    steps = [
        "1. vMF",
        "2. +Prompt",
        "3. +Raw OAS",
        "4. +Floor",
        "5. +Norm-Eq",
        "6. CS² (no R)",
        "7. TSV-M+CS²",
        "8. CS²-TF",
    ]
    d_split = [73.80, 73.80, 80.60, 80.60, 81.44, 77.23, 81.62, 82.72]
    z_split = [42.89, 63.67, 51.48, 71.72, 73.41, 72.46, 74.70, 75.02]
    zs_uni = [2.74, 12.46, 4.76, 28.56, 30.07, 38.61, 38.96, 41.55]
    bece = [25.62, 17.78, 20.50, 14.15, 15.14, 17.18, 14.50, 12.62]

    x = np.arange(len(steps))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05), layout="constrained")

    ax1.bar(x - w / 2, d_split, width=w, color=OKABE_BLUE, edgecolor="black", linewidth=0.5, label="D-Split (Delayed)")
    ax1.bar(
        x + w / 2,
        z_split,
        width=w,
        color=OKABE_GREEN,
        edgecolor="black",
        linewidth=0.5,
        hatch="//",
        label="Z-Split (Zero-Support)",
    )
    ax1.set_title("(a) 60-Cell CLIP-B/16 Ablation (Paired F1 %)", fontweight="bold")
    ax1.set_ylabel("Paired Macro-F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(steps, fontsize=6.4, rotation=28, ha="right")
    ax1.set_ylim(0, 99)
    ax1.annotate(
        "-12.19 pp\nOAS collapse",
        xy=(2 + w / 2, 51.48),
        xytext=(0.75, 22.0),
        fontsize=6.2,
        fontweight="bold",
        color=OKABE_VERMIL,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": OKABE_VERMIL, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": OKABE_VERMIL, "lw": 0.9},
    )
    ax1.annotate(
        "+21.93 pp Floor+Eq",
        xy=(4 + w / 2, 73.41),
        xytext=(3.4, 89.5),
        fontsize=6.2,
        fontweight="bold",
        color=OKABE_GREEN,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": OKABE_GREEN, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": OKABE_GREEN, "lw": 0.9},
    )
    ax1.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    ax2.plot(x, zs_uni, color=OKABE_GREEN, marker="o", linestyle="-", linewidth=2.0, markersize=4.5, label="ZS-Uni Recall (%) ↑")
    ax2.plot(x, bece, color=OKABE_VERMIL, marker="s", linestyle="--", linewidth=1.9, markersize=4.5, label="bECE (%) ↓")
    for xi, zv, bv in zip(x, zs_uni, bece):
        if xi in (0, 2, 4, 7):
            ax2.text(xi, zv + 2.0, f"{zv:.1f}", ha="center", va="bottom", fontsize=6.1, color=OKABE_GREEN, fontweight="bold")
            ax2.text(xi, bv - 4.0 if xi != 2 else bv + 2.0, f"{bv:.1f}", ha="center", va="bottom", fontsize=6.1, color=OKABE_VERMIL)
    ax2.set_title("(b) Zero-Support Recall (↑) & bECE (↓)", fontweight="bold")
    ax2.set_ylabel("Percentage Points (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(steps, fontsize=6.4, rotation=28, ha="right")
    ax2.set_ylim(0, 50)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    _save_fig(fig, "fig2_ablation_ladder", pdf_dir, png_dir)


def plot_fig3_closed_loop_pathology(pdf_dir: Path, png_dir: Path | None) -> None:
    protos = ["M3\nD-Txt", "M3\nD-Img", "M3\nZ-Txt", "M3\nZ-Img", "Cris.\nD-Txt", "Cris.\nD-Img", "Cris.\nZ-Txt", "Cris.\nZ-Img"]
    tf_f1 = [94.67, 94.67, 57.41, 92.45, 43.50, 43.50, 38.24, 39.04]
    cl_f1 = [92.88, 92.60, 54.44, 93.84, 42.62, 43.13, 34.43, 37.75]

    rhos_v4 = [0.00, 0.25, 0.50, 0.75, 0.90]
    b16_plug = [91.96, 92.30, 91.86, 91.56, 90.66]
    b16_raw = [74.51, 74.07, 73.72, 74.69, 74.14]
    sig_plug = [90.95, 91.27, 90.39, 90.11, 89.14]
    sig_raw = [64.89, 64.92, 65.08, 64.79, 64.58]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), layout="constrained")
    x = np.arange(len(protos))
    w = 0.36
    ax1.bar(x - w / 2, tf_f1, width=w, color=OKABE_BLUE, edgecolor="black", linewidth=0.5, label="CS²-TF (Frozen θ₀)")
    ax1.bar(x + w / 2, cl_f1, width=w, color=OKABE_VERMIL, edgecolor="black", linewidth=0.5, hatch="//", label="CS²-CL (Closed-Loop LoRA)")
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.set_title("(a) Closed-Loop LoRA Pathology (8 Cells, Seed 11)", fontweight="bold")
    ax1.set_ylabel("Paired Macro-F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(protos, fontsize=6.2)
    ax1.set_ylim(0, 112)
    ax1.annotate(
        "τ_I: 0.65→0.31",
        xy=(0 + w / 2, 92.88),
        xytext=(0.1, 103.5),
        fontsize=6.1,
        fontweight="bold",
        color=OKABE_VERMIL,
        arrowprops={"arrowstyle": "->", "color": OKABE_VERMIL, "lw": 0.8},
    )
    ax1.annotate(
        "-8.82 pp Img",
        xy=(2 + w / 2, 54.44),
        xytext=(2.0, 74.0),
        ha="center",
        fontsize=6.0,
        fontweight="bold",
        color=OKABE_VERMIL,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": OKABE_VERMIL, "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": OKABE_VERMIL, "lw": 0.8},
    )
    ax1.legend(loc="upper right", frameon=True, edgecolor="#CCCCCC")

    ax2.plot(rhos_v4, b16_plug, color=OKABE_BLUE, marker="o", linestyle="-", linewidth=2.0, markersize=4.5, label="CLIP-B/16 OPCM† (Cor. 1)")
    ax2.plot(rhos_v4, sig_plug, color=OKABE_GREEN, marker="^", linestyle="-.", linewidth=1.9, markersize=4.5, label="SigLIP-B/16 OPCM† (Cor. 1)")
    ax2.plot(rhos_v4, b16_raw, color=OKABE_VERMIL, marker="s", linestyle="--", linewidth=1.7, markersize=4.2, label="CLIP-B/16 OPCM Raw")
    ax2.plot(rhos_v4, sig_raw, color=OKABE_PURPLE, marker="D", linestyle=":", linewidth=1.7, markersize=4.2, label="SigLIP-B/16 OPCM Raw")
    ax2.annotate(
        "+16.5 to +26.4 pp\northogonal rescue",
        xy=(0.50, 90.39),
        xytext=(0.12, 79.0),
        fontsize=6.2,
        fontweight="bold",
        color=OKABE_BLUE,
        arrowprops={"arrowstyle": "->", "color": OKABE_BLUE, "lw": 0.9},
    )
    ax2.set_title("(b) Cor. 1 Rescue: DMD Sweep (20 Cells)", fontweight="bold")
    ax2.set_xlabel("Missingness Severity ρ (Matched V4 P3/P4 Mean)")
    ax2.set_ylabel("Paired Macro-F1 (%)")
    ax2.set_xticks(rhos_v4)
    ax2.set_ylim(48, 98)
    ax2.legend(loc="lower center", ncol=2, fontsize=5.8, frameon=True, edgecolor="#CCCCCC")

    _save_fig(fig, "fig3_closed_loop_pathology", pdf_dir, png_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ICCV CS2-TF publication figures.")
    parser.add_argument("--pdf-dir", type=Path, default=Path("paper_iccv/figures"))
    parser.add_argument("--png-dir", type=Path, default=None)
    args = parser.parse_args()
    _apply_rc()
    plot_fig1_positivity_cliff(args.pdf_dir, args.png_dir)
    plot_fig2_ablation_ladder(args.pdf_dir, args.png_dir)
    plot_fig3_closed_loop_pathology(args.pdf_dir, args.png_dir)
    print(f"GENERATED_3_FIGURES_IN: {args.pdf_dir}")


if __name__ == "__main__":
    main()
