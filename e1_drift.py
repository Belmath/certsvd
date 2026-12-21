"""E1: loss of orthogonality and step defect over 10^4 updates, with and without the
reorthogonalisation pass in the basis augmentation. 500 x 500 LJ block, fixed rank.
Writes results/e1.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream  # noqa: E402

m, steps, every = 500, 10000, 1000
rows = []
for reorth in (True, False):
    st = LJBlockStream(m, m, seed=0, gap_ratio=1.0)
    s = np.linalg.svd(st.A, compute_uv=False)
    k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * np.linalg.norm(s))
    cs = CertifiedSVD(st.A.copy(), rank=k, ells=(2 * k,), reorth=reorth)
    for t in range(1, steps + 1):
        cs.update(*st.next())
        if t % every == 0:
            I = np.eye(cs.S.size)
            eps = np.linalg.norm(st.A - cs.approx())
            row = dict(reorth=reorth, step=t, k=k,
                       orth_U=float(np.linalg.norm(cs.U.T @ cs.U - I)),
                       orth_V=float(np.linalg.norm(cs.V.T @ cs.V - I)),
                       omega_sum_over_eps=cs.omega_sum / eps,
                       H_over_eps=cs.certificates()[f"H{2*k}"] / eps,
                       valid=bool(eps <= cs.certificates()[f"H{2*k}"] * (1 + 1e-12)))
            rows.append(row)
            print({a: (float(f"{b:.3g}") if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
os.makedirs("results", exist_ok=True)
with open("results/e1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
