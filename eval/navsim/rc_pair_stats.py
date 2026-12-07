"""Merge per-shard rcp_* CSVs and compute paired statistics against the np arm."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("RESULTS_RAW", "results/raw"),
                    help="directory containing rcp_*_sh*/rcp_*.csv")
    ap.add_argument("--out", default=None, help="output csv (default: <root>/rcp_summary.csv)")
    a = ap.parse_args()
    root = a.root
    out = a.out or os.path.join(root, "rcp_summary.csv")

    rows = {}
    for f in glob.glob(f"{root}/rcp_*_sh*/rcp_*.csv"):
        tag = os.path.basename(f)[:-4]
        parts = tag.split("_")
        if len(parts) != 4:
            continue
        _, sz, arm, sh = parts
        d = pd.read_csv(f)
        d = d[d.token != "average"]
        rows.setdefault((sz, arm), []).append(d)

    result = []
    for sz in sorted({k[0] for k in rows}):
        arms = {arm: pd.concat(v) for (s, arm), v in rows.items() if s == sz}
        if "np" not in arms:
            continue
        base = arms["np"].set_index("token")
        for arm, d in sorted(arms.items()):
            d = d.set_index("token")
            common = base.index.intersection(d.index)
            x = base.loc[common, "score"].astype(float)
            y = d.loc[common, "score"].astype(float)
            diff = (y - x).values
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
            result.append(dict(
                size=sz, arm=arm, n=len(d), n_paired=len(common),
                valid=int((d.valid.astype(str) == "True").sum()),
                pdms=round(float(d.score.astype(float).mean()), 4),
                delta=round(float(diff.mean()), 4),
                se=round(float(se), 4),
                ci95=f"[{diff.mean()-1.96*se:+.4f},{diff.mean()+1.96*se:+.4f}]",
                agree=round(float((np.abs(diff) < 1e-6).mean()), 3),
            ))
    df = pd.DataFrame(result)
    print(df.to_string(index=False))
    df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
