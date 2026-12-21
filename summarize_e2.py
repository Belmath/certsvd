"""Summarise results/e2_summary.csv as mean ± std over seeds."""
import csv
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open("results/e2_summary.csv")))
groups = defaultdict(list)
for r in rows:
    groups[(r["problem"], int(r["m"]))].append(r)

cols = ["final_B", "final_H_l1", "final_H_l2", "final_H_l4", "final_H_full", "final_low_l2", "omega_rel"]
print("problem   m   k      " + "  ".join(f"{c:>14}" for c in cols) + "   secs")
for (p, m), rs in sorted(groups.items()):
    ks = [int(r["k"]) for r in rs]
    out = []
    for c in cols:
        v = np.array([float(r[c]) for r in rs if r.get(c) not in (None, "")])
        out.append("—".rjust(14) if v.size == 0 else
                   (f"{v.mean():9.3g}±{v.std():<4.2g}" if c != "omega_rel" else f"{v.max():14.2e}"))
    secs = np.mean([float(r["secs"]) for r in rs])
    print(f"{p:6} {m:5} {min(ks):3}-{max(ks):<3} " + "  ".join(out) + f"   {secs:6.1f}")
