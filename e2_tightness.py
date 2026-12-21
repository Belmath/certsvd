"""E2: tightness of the certificates (fixed retained rank).

For each problem and seed, run the stream, and at checkpoints record the true error
eps_t and the certificates: summed bound B_t, hybrid H_t and lower bound for each
tracking rank ell. Writes results/e2_checkpoints.csv and results/e2_summary.csv.

Usage: python experiments/e2_tightness.py [--quick]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream, entry_update_stream  # noqa: E402

fro = np.linalg.norm


def rank_for_tol(A, tol):
    s = np.linalg.svd(A, compute_uv=False)
    for r in range(1, s.size + 1):
        if np.sqrt(np.sum(s[r:] ** 2)) <= tol * np.linalg.norm(s):
            return r
    return s.size


def run_one(problem, m, n, seed, steps, check_every, writer):
    if problem == "entry":
        A, ups = entry_update_stream(seed, m=m, n=n)
        k = 5
        nxt = lambda: next(ups)
        exact = {"A": A.copy()}

        def step():
            L, R = nxt()
            exact["A"] += L @ R.T
            return L, R
        get_A = lambda: exact["A"]
        A0 = A
    else:
        st = LJBlockStream(m, n, seed, gap_ratio=1.0)
        A0 = st.A.copy()
        k = rank_for_tol(A0, 1e-3)
        step, get_A = st.next, (lambda: st.A)
    ells = [k, 2 * k, 4 * k]
    if min(m, n) <= 250:
        ells.append(min(m, n))
    ells = sorted(set(e for e in ells if e <= min(m, n)))
    cs = CertifiedSVD(A0, rank=k, ells=tuple(ells))
    t0 = time.perf_counter()
    rows = []
    for t in range(1, steps + 1):
        L, R = step()
        cs.update(L, R)
        if t % check_every == 0 or t == steps:
            eps = fro(get_A() - cs.approx())
            c = cs.certificates()
            row = dict(problem=problem, m=m, n=n, seed=seed, k=k, step=t, eps=eps,
                       summed=c["summed"], omega_sum=cs.omega_sum)
            for e in ells:
                row[f"H{e}"], row[f"low{e}"] = c[f"H{e}"], c[f"low{e}"]
                # validity check of the theory on every checkpoint
                assert eps <= c[f"H{e}"] * (1 + 1e-9) + 1e-14, (problem, m, seed, t, e)
            assert eps <= c["summed"] * (1 + 1e-9)
            rows.append(row)
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})
    return k, ells, rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="*", default=[100, 250, 500, 1000, 2000])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    if args.quick:
        args.sizes, args.seeds, args.steps = [100], 2, 500
    out = "results/quick" if args.quick else "results"   # --quick never overwrites the paper's results
    os.makedirs(out, exist_ok=True)
    fields = ["problem", "m", "n", "seed", "k", "step", "eps", "summed", "omega_sum"]
    fields += [f"{p}{e}" for e in range(1, 2001) for p in ("H", "low")]
    summary = []
    with open(f"{out}/e2_checkpoints.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        jobs = [("entry", 50, 40, 6000, 50)] + [("lj", s, s, args.steps, 25) for s in args.sizes]
        if args.quick:
            jobs = [("entry", 50, 40, 1000, 50)] + [("lj", s, s, args.steps, 25) for s in args.sizes]
        for prob, m, n, steps, ce in jobs:
            for seed in range(args.seeds):
                k, ells, rows, secs = run_one(prob, m, n, seed, steps, ce, w)
                f.flush()
                fin = rows[-1]
                rec = dict(problem=prob, m=m, seed=seed, k=k, steps=steps, secs=round(secs, 1),
                           final_B=fin["summed"] / fin["eps"],
                           max_B=max(r["summed"] / r["eps"] for r in rows),
                           omega_rel=fin["omega_sum"] / fin["eps"])
                for tag, e in zip(("l1", "l2", "l4", "full"), ells + [None] * 4):
                    if e is None:
                        continue
                    if tag == "full" or (tag != "full" and e == min(m, n)):
                        tag = "full"
                    rec[f"final_H_{tag}"] = fin[f"H{e}"] / fin["eps"]
                    rec[f"max_H_{tag}"] = max(r[f"H{e}"] / r["eps"] for r in rows)
                    rec[f"final_low_{tag}"] = fin[f"low{e}"] / fin["eps"]
                    rec[f"ell_{tag}"] = e
                summary.append(rec)
                print({k2: (float(f"{v:.4g}") if isinstance(v, float) else v) for k2, v in rec.items()},
                      flush=True)
    keys = sorted({k2 for r in summary for k2 in r}, key=lambda s: (s not in ("problem", "m", "seed", "k"), s))
    with open(f"{out}/e2_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
