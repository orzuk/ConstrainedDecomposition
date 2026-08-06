#!/usr/bin/env python3
"""
make_paper_figure.py
====================
Publication-quality log-log scaling figure and LaTeX slope table for the paper
(Referee #2 asked for "log-log plots of runtime versus matrix dimension n or
subspace dimension m" validating Table 1).

    python3 make_paper_figure.py --outdir scaling_outputs

Writes
    scaling_outputs/fig_scaling_vs_n.pdf   vector figure, drop straight into LaTeX
    scaling_outputs/slope_table.tex        \\begin{tabular} of fit vs Table 1
    scaling_outputs/fig_scaling_vs_n.png   raster preview, for eyeballing only

Design notes (this is a print figure for a SIAM journal, not a dashboard):
  * one axis, log-log, no title; the caption belongs in LaTeX;
  * identity is carried by MARKER and LINESTYLE as well as hue, so the figure
    survives grayscale printing and colour-vision deficiency alike;
  * hues are the Okabe-Ito subset #0072B2/#D55E00/#009E73/#E69F00, extended with
    #CC79A7 (circulant) and #56B4E9 (dense Newton-CG) from the same palette,
    validated for adjacent-pair CVD separation (worst deutan dE 11.0) and the
    normal-vision floor; the generic-solver reference curve is neutral grey
    because it makes no Table 1 claim;
  * each curve carrying a Table 1 exponent gets a thin dashed guide of exactly
    that slope, so the reader can check the claim by eye rather than trusting
    the fitted number;
  * serif text and cm mathtext to match the surrounding LaTeX.
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyze_scaling import load_shards, fit_slope, REF

# The generic dense-path solver on a banded instance is covered by Table 1's
# Dense / Newton-CG row, O(n^3 + N_cg (n^3 + m n^2)), so it does carry an
# n^3 claim even though analyze_scaling leaves it None.
REF = dict(REF, IVg=3)

# --- style parameters -------------------------------------------------------
# hue, marker, linestyle.  Marker+linestyle are the primary redundant encoding.
STYLE = {
    "IVb": ("#0072B2", "o", "-",  r"banded, $O(nb^2)$ solver"),
    "IV":  ("#0072B2", "o", "-",  r"banded, $O(nb^2)$ solver"),
    "V":   ("#CC79A7", "v", "-",  r"circulant, FFT solver"),
    "I":   ("#D55E00", "s", "-",  r"dense, exact Newton"),
    "Id":  ("#56B4E9", "P", "-",  r"dense, primal Newton-CG"),
    "II":  ("#009E73", "^", "-",  r"dense, dual Newton-CG"),
    "III": ("#E69F00", "D", "-",  r"group-invariant"),
    "IVg": ("#666666", "x", "-",  r"banded, generic solver"),
}
ORDER = ["IVb", "IV", "V", "I", "Id", "II", "III", "IVg"]


def _apply_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        # Type 3 is matplotlib's default and is rejected by SIAM and most
        # publishers; 42 embeds TrueType subsets instead.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "figure.dpi": 150,
    })
    return plt


def make_figure(df, out_pdf, out_png, col="time_per_iter"):
    plt = _apply_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.0))

    fits = {}
    present = [e for e in ORDER if not df[df["example"] == e].empty]
    # IV and IVb are the same solver; prefer the wider-range IVb if both exist
    if "IVb" in present and "IV" in present:
        present.remove("IV")

    for ex in present:
        d = df[df["example"] == ex]
        g = d.groupby("n")[col].median().sort_index()
        ns, ts = g.index.values.astype(float), g.values.astype(float)
        ok = ts > 0
        if ok.sum() < 2:
            print(f"  skipping Ex {ex}: no positive per-iteration times")
            continue
        ns, ts = ns[ok], ts[ok]
        colour, marker, ls, label = STYLE[ex]
        slope = fit_slope(ns, ts)
        if abs(slope) < 5e-3:
            slope = 0.0
        fits[ex] = (slope, ns.min(), ns.max(), len(d))

        ax.loglog(ns, ts, marker=marker, linestyle=ls, color=colour,
                  label=f"{label} ({slope:.2f})",
                  markerfacecolor="white", markeredgewidth=1.2, zorder=3)

        # guide line of exactly the exponent Table 1 claims
        ref = REF.get(ex)
        if ref is not None and ref > 0:
            mid = len(ns) // 2
            anchor = ts[mid] / (ns[mid] ** ref)
            ax.loglog(ns, anchor * ns ** ref, ls=":", color=colour,
                      linewidth=1.6, alpha=0.9, zorder=2)
            dy = -8 if ex == "IVg" else -1   # else it collides with Ex. I's
            ax.annotate(rf"$n^{{{ref}}}$", xy=(ns[-1], anchor * ns[-1] ** ref),
                        xytext=(3, dy), textcoords="offset points",
                        color=colour, fontsize=8, va="center")
        elif ref == 0:
            mid = len(ns) // 2
            ax.loglog(ns, np.full_like(ns, ts[mid]), ls=":", color=colour,
                      linewidth=1.6, alpha=0.9, zorder=2)
            ax.annotate(r"$n^0$", xy=(ns[-1], ts[mid]),
                        xytext=(3, -1), textcoords="offset points",
                        color=colour, fontsize=8, va="center")

    ax.set_xlabel(r"matrix dimension $n$")
    ax.set_ylabel(r"seconds per iteration")
    ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.4)
    # 7 entries do not fit inside the axes without covering the dense curves and
    # their slope guides.  Placing them in one column to the RIGHT rather than
    # below keeps the figure short, and vertical space is what costs pages.
    ax.set_xlim(right=2e6)
    ax.legend(loc="lower right", bbox_to_anchor=(1.015, 0.015), ncol=1,
              handlelength=2.2, fontsize=6.5, labelspacing=0.35,
              borderaxespad=0.0, frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout(pad=0.4)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_pdf}\nwrote {out_png}")
    return fits


def make_table(fits, out_tex):
    rows = []
    for ex, (slope, nmin, nmax, npts) in fits.items():
        ref = REF.get(ex)
        refs = "--" if ref is None else f"${ref}$"
        name = STYLE[ex][3]
        rows.append(f"  {name} & ${int(nmin)}$--${int(nmax)}$ & {refs} & "
                    f"${slope:.2f}$ \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{tabular}{lccc}\n"
        "\\toprule\n"
        "Setting & $n$ range & Table~\\ref{tab:per_iteration_complexity} & "
        "measured slope \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    with open(out_tex, "w") as fh:
        fh.write(tex)
    print(f"wrote {out_tex}")
    print("\n" + tex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="scaling_outputs")
    args = ap.parse_args()

    df = load_shards(args.outdir, "n")
    if df is None:
        raise SystemExit(f"no scaling_vs_n*.csv in {args.outdir}")
    fits = make_figure(df,
                       os.path.join(args.outdir, "fig_scaling_vs_n.pdf"),
                       os.path.join(args.outdir, "fig_scaling_vs_n.png"))
    make_table(fits, os.path.join(args.outdir, "slope_table.tex"))
