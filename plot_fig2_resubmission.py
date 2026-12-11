# -*- coding: utf-8 -*-
"""Generate Fig. 2 for IEEE GRSL resubmission directly from verified JSON counts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "data" / "step4_manuscript_verified_numbers.json"
OUT_DIR = Path(__file__).resolve().parent


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    f2 = data["fig2_data"]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.labelsize"] = 8.8
    plt.rcParams["axes.titlesize"] = 9.0
    plt.rcParams["xtick.labelsize"] = 8.2
    plt.rcParams["ytick.labelsize"] = 8.2
    plt.rcParams["legend.fontsize"] = 7.4

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.15, 2.85), dpi=300, gridspec_kw={"width_ratios": [1.06, 1.04]}
    )

    tols = np.array(f2["panel_a_tolerances_m"], dtype=float)
    whu = f2["panel_a_whu_lrnet_minus_unet_fixed11_bf1"]
    w_diff = np.array(whu["diff_pp"], dtype=float)
    w_ci = np.array(whu["ci95_pp"], dtype=float)
    w_yerr = np.vstack([w_diff - w_ci[:, 0], w_ci[:, 1] - w_diff])

    lev = f2["panel_a_levir_lrnet_minus_unet_fixed5_bf1"]
    l_diff = np.array(lev["diff_pp"], dtype=float)
    l_ci = np.array(lev["ci95_pp"], dtype=float)
    l_yerr = np.vstack([l_diff - l_ci[:, 0], l_ci[:, 1] - l_diff])

    c_whu = "#1f5aa6"
    c_lev = "#d55e00"

    ax1.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax1.errorbar(
        tols, w_diff, yerr=w_yerr, fmt="-o", color=c_whu, ecolor=c_whu,
        elinewidth=1.25, capsize=4.2, markersize=5.6, markeredgecolor="white",
        markeredgewidth=0.5, linewidth=1.6, label="WHU-CD (11-px frame)", zorder=3,
    )
    ax1.errorbar(
        tols, l_diff, yerr=l_yerr, fmt="--s", color=c_lev, ecolor=c_lev,
        elinewidth=1.6, capsize=2.6, markersize=4.9, markeredgecolor="white",
        markeredgewidth=0.5, linewidth=1.5, label="LEVIR-CD (5-px frame)", zorder=4,
    )

    w_ann = [(0.44, -1.15, "right", "center"), (0.93, 1.48, "right", "center"), (1.93, 1.68, "right", "center")]
    for yi, (tx, ty, ha, va) in zip(w_diff, w_ann):
        ax1.text(tx, ty, f"{yi:+.2f}", ha=ha, va=va, fontsize=7.6, fontweight="bold", color=c_whu)

    l_ann = [(0.44, 1.60, "right", "center"), (1.06, -0.58, "left", "center"), (2.00, -0.64, "center", "center")]
    for yi, (tx, ty, ha, va) in zip(l_diff, l_ann):
        ax1.text(tx, ty, f"{yi:+.2f}", ha=ha, va=va, fontsize=7.6, fontweight="bold", color=c_lev)

    ax1.set_xticks(tols)
    ax1.set_xticklabels(["0.5 m", "1.0 m", "2.0 m"])
    ax1.set_xlim(0.24, 2.24)
    ax1.set_ylim(-3.85, 3.75)
    ax1.set_xlabel("Matching Physical Tolerance $\\theta$")
    ax1.set_ylabel("BF1 Difference: LRNet $-$ U-Net (pp)")
    ax1.legend(
        bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, frameon=True,
        framealpha=0.95, edgecolor="#cccccc", borderpad=0.3, columnspacing=1.0, handletextpad=0.45,
    )
    ax1.set_title("(a) BF1 difference across tolerances", pad=22)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    pb = f2["panel_b_whu_siam_minus_unet_1m_adaptive_bf1"]
    rows = [
        ("All test tiles\n(n = 2,537)", pb["all_2537_diff_pp"], pb["all_2537_ci95_pp"], "#1f5aa6", "o"),
        ("BF1-comparable tiles\n(n = 587)", pb["comp_587_diff_pp"], pb["comp_587_ci95_pp"], "#008073", "s"),
        ("Paired shift\n(subset \u2212 full set)", pb["shift_diff_pp"], pb["shift_ci95_pp"], "#b83b20", "D"),
    ]
    y_pos = np.array([2.2, 1.25, 0.15])

    ax2.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=1)
    ax2.axhline(0.70, color="#bbbbbb", linewidth=0.75, linestyle="-", zorder=0)

    for yi, (_label, est, ci, col, marker) in zip(y_pos, rows):
        xerr = np.array([[est - ci[0]], [ci[1] - est]])
        ax2.errorbar(est, yi, xerr=xerr, fmt=marker, color=col, ecolor=col, elinewidth=1.6, capsize=3.6, markersize=5.4, zorder=3)
        ci_txt = f"{est:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        ax2.text(est, yi + 0.24, ci_txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col,
                 bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92), zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlim(-2.65, 2.35)
    ax2.set_ylim(-0.35, 2.85)
    ax2.set_xlabel("1.0 m Adaptive BF1 Difference / Shift (pp)")
    ax2.set_title("(b) Tile-filtering shift on WHU-CD (SiamDiff \u2212 U-Net)", pad=22)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig2_tolerance_and_filtering.png", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig2_tolerance_and_filtering.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
