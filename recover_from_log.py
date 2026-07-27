#!/usr/bin/env python3
"""
recover_from_log.py
===================
Rebuild a scaling CSV shard from a job's stdout log.

Every measured point is echoed by sweep() as a line of the form

  [IVg] n=  4000 m=7997 seed=0  total=  62.171s  iters=  4  per_iter=  6.48260s
        floor= 71.394s  recon=1.2e-13

so a log is a complete record of the measurements even when the CSV was lost.
This exists because concurrent phases used to write the same CSV and clobber one
another; the shard scheme in scaling_benchmark.py prevents that going forward,
but logs from earlier runs can still be recovered here.

Usage:
  python3 recover_from_log.py scaling_gen_45673006.out --outdir scaling_outputs
  python3 recover_from_log.py scaling_*.out --outdir scaling_outputs --tag recovered
"""
import argparse
import os
import re
import sys

import pandas as pd

LINE = re.compile(
    r"^\[(?P<example>[A-Za-z]+)\]\s+"
    r"n=\s*(?P<n>\d+)\s+"
    r"m=(?P<m>[-\d.]+|nan)\s+"
    r"seed=(?P<seed>\d+)\s+"
    r"total=\s*(?P<time_total>[\d.eE+-]+)s\s+"
    r"iters=\s*(?P<iters>\d+)\s+"
    r"per_iter=\s*(?P<time_per_iter>[-\d.eE+]+)s\s+"
    r"floor=\s*(?P<time_floor>[-\d.eE+]+)s\s+"
    r"recon=(?P<recon>[\d.eE+-]+|nan)"
)


def parse(paths):
    rows = []
    for path in paths:
        n_before = len(rows)
        with open(path, errors="replace") as fh:
            for line in fh:
                mt = LINE.match(line.strip())
                if not mt:
                    continue
                d = mt.groupdict()
                rec = {"example": d["example"], "n": int(d["n"]),
                       "seed": int(d["seed"]), "iters": int(d["iters"]),
                       "time_total": float(d["time_total"]),
                       "time_per_iter": float(d["time_per_iter"]),
                       "time_floor": float(d["time_floor"]),
                       "recon": float(d["recon"]) if d["recon"] != "nan" else float("nan"),
                       "threads": 1}
                try:
                    rec["m"] = float(d["m"])
                except ValueError:
                    rec["m"] = float("nan")
                rows.append(rec)
        print(f"  {path}: {len(rows) - n_before} point(s)")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="job stdout logs to parse")
    ap.add_argument("--outdir", default="scaling_outputs")
    ap.add_argument("--tag", default=None,
                    help="shard tag (default: the example names found in the logs)")
    ap.add_argument("--mode", default="n", choices=["n", "m"])
    args = ap.parse_args()

    df = parse(args.logs)
    if df.empty:
        sys.exit("no measurement lines found -- did those jobs produce any output?")

    tag = args.tag or "-".join(sorted(df["example"].unique()))
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, f"scaling_vs_{args.mode}__{tag}.csv")
    df.to_csv(out, index=False)
    print(f"\nwrote {out}: {len(df)} rows, examples {sorted(df['example'].unique())}")
    print(f"now run:  python3 analyze_scaling.py --outdir {args.outdir}")
