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

import glob

import numpy as np
import pandas as pd


def load_shards(outdir, mode):
    """Merge every per-phase shard scaling_vs_<mode>__*.csv (plus a legacy
    un-sharded scaling_vs_<mode>.csv) into one DataFrame."""
    paths = sorted(glob.glob(os.path.join(outdir, f"scaling_vs_{mode}__*.csv")))
    legacy = os.path.join(outdir, f"scaling_vs_{mode}.csv")
    if os.path.exists(legacy):
        paths.append(legacy)
    frames = []
    for p in paths:
        try:
            d = pd.read_csv(p)
            if len(d):
                frames.append(d)
        except Exception as exc:
            print(f"  warning: could not read {p}: {exc}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if "m" not in df:
        df["m"] = np.nan
    df = df.drop_duplicates(subset=["example", "n", "seed", "m"], keep="last")
    print(f"merged {len(paths)} shard(s): {len(df)} rows, "
          f"examples {sorted(df['example'].unique())}")
    return df

# exponent Table 1 claims for the per-iteration cost as a function of n
REF = {"I": 3, "Id": 3, "II": 3, "III": 0, "IV": 1, "IVb": 1, "IVg": None, "V": 1}
NAME = {"I": "dense, small S (exact Newton)",
        "Id": "dense, small S (Newton-CG)",
        "II": "dense, tridiag S-perp (dual Newton-CG)",
        "III": "group-invariant (block-efficient)",
        "IV": "banded, O(n b^2) solver",
        "IVb": "banded, O(n b^2) solver, band storage (large n)",
        "IVg": "banded, generic solver (reference, no Table 1 claim)",
        "V": "circulant, FFT solver, m fixed (O(n log n))"}
ORDER = ["I", "Id", "II", "III", "IV", "IVb", "IVg", "V"]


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

        # The verdict is ONE-SIDED by design.  Table 1 states upper bounds that
        # are proved, some of them deliberately loose, so a measured exponent at
        # or below the tabulated one confirms the bound; only exceeding it is a
        # failure.  A symmetric test would report a faster-than-guaranteed run
        # as a defect, which inverts the meaning of an upper bound.
        if notes:
            verdict = "UNRELIABLE: " + "; ".join(notes)
        elif ref is None:
            verdict = "reference curve (no claim)"
        elif slope <= ref + 0.25:
            if slope < ref - 0.25:
                verdict = f"PASS (below the {ref} bound by {ref - slope:.2f})"
            else:
                verdict = f"PASS (matches {ref})"
        else:
            verdict = f"FAIL (exceeds the {ref} bound by {slope - ref:.2f})"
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

    if args.csv:
        if not os.path.exists(args.csv):
            raise SystemExit(f"no CSV at {args.csv}")
        df = pd.read_csv(args.csv)
        print(f"read {args.csv}: {len(df)} rows, "
              f"examples {sorted(df['example'].unique())}\n")
    else:
        # merge every per-phase shard; concurrent phases each write their own
        df = load_shards(args.outdir, "n")
        if df is None:
            raise SystemExit(
                f"no scaling_vs_n*.csv in {args.outdir} -- did the sweep actually run?\n"
                f"if a job printed results but wrote no CSV, recover them with:\n"
                f"  python3 recover_from_log.py <job>.out --outdir {args.outdir}")
        print()
    report(df)

    # Table 1's Newton-CG rows carry an explicit N_cg factor, so the cost per
    # NEWTON iteration bundles the structural cost with however N_cg grows.
    # Where the CG count was recorded, also fit the cost per CG iteration, which
    # is what the inner term of those rows bounds.
    if "time_per_cg" in df and df["time_per_cg"].notna().any():
        print()
        print("=" * 100)
        print("PER-CG-ITERATION SCALING vs n   (Newton-CG examples only; N_cg divided out)")
        print("=" * 100)
        print(f"{'ex':<5}{'n range':<18}{'fit/CG':>8}{'fit/iter':>10}{'median N_cg':>13}")
        print("-" * 100)
        for ex in ORDER:
            d = df[(df["example"] == ex) & df["time_per_cg"].notna()]
            if d.empty:
                continue
            g = d.groupby("n")["time_per_cg"].median().sort_index()
            gi = d.groupby("n")["time_per_iter"].median().sort_index()
            ncg = d.groupby("n")["cg_iters"].median()
            rng = f"{g.index.min()}-{g.index.max()}"
            print(f"{ex:<5}{rng:<18}{fit_slope(g.index.values, g.values):>8.2f}"
                  f"{fit_slope(gi.index.values, gi.values):>10.2f}"
                  f"{ncg.median():>13.0f}")

    dm = load_shards(args.outdir, "m")
    if dm is not None:
        print()
        print("=" * 100)
        print("Ex. I: cost vs m at fixed n")
        print("=" * 100)
        for c in ("time_per_iter", "time_total"):
            if c in dm:
                gm = dm.groupby("m")[c].median().sort_index()
                print(f"  {c:<16} m={gm.index.min()}-{gm.index.max()}  "
                      f"fit slope {fit_slope(gm.index.values, gm.values):.2f}")
