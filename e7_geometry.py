"""E7: LJ geometry sweep, one factor at a time around the baseline
(gap ratio 1, density 0.8, step 0.05); 500 x 500 blocks, 3 moves per atom, 3 seeds,
fixed rank at relative error 1e-3. Writes results/e7.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream  # noqa: E402

fro = np.linalg.norm
BASE = dict(gap_ratio=1.0, density=0.8, step=0.05)
SETTINGS = [("baseline", {})] + [(f"gap={g}", {"gap_ratio": g}) for g in (0.5, 2.0)] \
    + [(f"density={d}", {"density": d}) for d in (0.5, 1.0)] \
    + [(f"step={s}", {"step": s}) for s in (0.02, 0.1)]


def job(args):
    name, over, seed = args
    p = dict(BASE, **over)
    m = 500
    st = LJBlockStream(m, m, seed, **p)
    s = np.linalg.svd(st.A, compute_uv=False)
    k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * fro(s))
    cs = CertifiedSVD(st.A.copy(), rank=k, ells=(k, 2 * k))
    for _ in range(6 * m):
        cs.update(*st.next())
    eps = fro(st.A - cs.approx()); c = cs.certificates()
    assert eps <= c[f"H{2*k}"] * (1 + 1e-9)
    return dict(setting=name, seed=seed, k=k, B=c["summed"] / eps, H_k=c[f"H{k}"] / eps,
                H_2k=c[f"H{2*k}"] / eps, low_2k=c[f"low{2*k}"] / eps)


if __name__ == "__main__":
    jobs = [(n, o, s) for n, o in SETTINGS for s in range(3)]
    with Pool(2) as pool:
        rows = pool.map(job, jobs)
    for r in rows:
        print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in r.items()})
    os.makedirs("results", exist_ok=True)
    with open("results/e7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
