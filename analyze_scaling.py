#!/usr/bin/env python3
"""
analyze_scaling.py
==================
Read the scaling-benchmark CSVs and report, per example, the fitted log-log
slope against the exponent Table 1 claims, plus a PASS/FAIL/UNRELIABLE verdict.

    python3 analyze_scaling.py [--outdir scaling_outputs]

The point is to make the verdict mechanical rather than an eyeball judgement.
A run is only meaningful if the measurement is above the noise floor, so each
example is also checked for the two failure modes we actually hit:

  * negative per-iteration times  -> the differenced signal is below timer noise
    (happens when the true per-iteration cost is microseconds but it is being
    extracted by subtracting two multi-second runs, e.g. Ex. III);
  * large seed-to-seed spread     -> the per-iteration cost is not a constant,
    typically because a varying number of inner CG iterations is folded into it
    (e.g. Ex. II, whose Table 1 bound carries an explicit N_cg factor).

Ratios matter more than the fit: for a clean power law of degree p, the cost
should multiply by 2^p every time n doubles.
"""
import argparse
import os

import numpy as np
import pandas as pd

# exponent Table 1 claims for the per-iteration cost as a function of n
REF = {"I": 3, "II": 3, "III": 0, "IV": 1, "IVb": 1, "IVg": None}
NAME = {"I": "dense, small S (exact Newton)",
        "II": "dense, tridiag S-perp (dual Newton-CG)",
        "III": "group-invariant (block-efficient)",
        "IV": "banded, O(n b^2) solver",
        "IVb": "banded, O(n b^2) solver, band storage (large n)",
        "IVg": "banded, generic solver (reference, no Table 1 claim)"}
ORDER = ["I", "II", "III", "IV", "IVb", "IVg"]


def fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = (x > 0) & (y > 0)
    if good.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(x[good]), np.log(y[good]), 1)[0])


def report(df, col="time_per_iter"):
    print("=" * 100)
    print(f"PER-ITERATION SCALING vs n   (column: {col})")
    print("=" * 100)
    print(f"{'ex':<5}{'description':<50}{'n range':<18}{'fit':>6}{'ref':>5}  verdict")
    print("-" * 100)
    verdicts = {}
    for ex in ORDER:
        d = df[df["example"] == ex]
        if d.empty:
            continue
        g = d.groupby("n")[col].median().sort_index()
        ns, ts = g.index.values, g.values
        slope = fit_slope(ns, ts)
        ref = REF.get(ex)

        # --- reliability checks ------------------------------------------
        notes = []
        if (ts <= 0).any():
            notes.append("NEGATIVE times: below timer noise")
        spread = d.groupby("n")[col].agg(
            lambda v: (v.max() - v.min()) / max(abs(np.median(v)), 1e-15))
        if (spread > 1.0).any():
            notes.append(f"seed spread up to {spread.max():.1f}x")
        if len(ns) < 3:
            notes.append("fewer than 3 sizes")

        if notes:
            verdict = "UNRELIABLE: " + "; ".join(notes)
        elif ref is None:
            verdict = "reference curve (no claim)"
        elif abs(slope - ref) <= 0.25:
            verdict = f"PASS (within 0.25 of {ref})"
        else:
            verdict = f"FAIL (off by {abs(slope - ref):.2f})"
        verdicts[ex] = verdict
        rng = f"{ns.min()}-{ns.max()}"
        rs = "-" if ref is None else str(ref)
        print(f"{ex:<5}{NAME.get(ex, ''):<50}{rng:<18}{slope:>6.2f}{rs:>5}  {verdict}")

    # --- per-example doubling table --------------------------------------
    for ex in ORDER:
        d = df[df["example"] == ex]
        if d.empty:
            continue
        g = d.groupby("n")[col].median().sort_index()
        ref = REF.get(ex)
        print()
        print(f"--- Ex {ex}: {NAME.get(ex, '')} ---")
        if ref is not None:
            print(f"    expected ratio per doubling of n: {2 ** ref:g}")
        print(f"{'n':>10}{'sec/iter':>14}{'ratio':>9}{'per doubling':>15}"
              f"{'seeds':>7}{'recon':>11}")
        prev_n = prev_v = None
        for n, v in g.items():
            sub = df[(df["example"] == ex) & (df["n"] == n)]
            if prev_v is None or prev_v <= 0 or v <= 0:
                ratio = dbl = ""
            else:
                ratio = f"{v / prev_v:.2f}"
                # normalise the ratio to a single doubling of n
                dbl = f"{(v / prev_v) ** (np.log(2) / np.log(n / prev_n)):.2f}"
            rec = sub["recon"].median() if "recon" in sub else np.nan
            print(f"{n:>10}{v:>14.5f}{ratio:>9}{dbl:>15}{len(sub):>7}{rec:>11.1e}")
            prev_n, prev_v = n, v
    return verdicts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="scaling_outputs")
    ap.add_argument("--csv", default=None, help="explicit path to a vs-n CSV")
    args = ap.parse_args()

    path = args.csv or os.path.join(args.outdir, "scaling_vs_n.csv")
    if not os.path.exists(path):
        raise SystemExit(f"no CSV at {path} -- did the sweep actually run?")
    df = pd.read_csv(path)
    print(f"read {path}: {len(df)} rows, "
          f"examples {sorted(df['example'].unique())}\n")
    report(df)

    mpath = os.path.join(args.outdir, "scaling_vs_m.csv")
    if os.path.exists(mpath):
        dm = pd.read_csv(mpath)
        print()
        print("=" * 100)
        print("Ex. I: cost vs m at fixed n")
        print("=" * 100)
        for c in ("time_per_iter", "time_total"):
            if c in dm:
                gm = dm.groupby("m")[c].median().sort_index()
                print(f"  {c:<16} m={gm.index.min()}-{gm.index.max()}  "
                      f"fit slope {fit_slope(gm.index.values, gm.values):.2f}")
