"""E3 (validated): adaptive rank, rigorous double-precision certificates and rank test (certsvd.validated);
original description follows.
E3: adaptive rank under a relative tolerance; summed vs hybrid certificate.

For each block size, tolerance, certificate and seed: run `moves` single-atom moves
per atom, select the rank with the chosen certificate, refresh (full SVD of the
exact block) whenever no rank <= rmax can be certified. Records refreshes, mean and
max rank, max true relative error / tau at checkpoints, and wall time.
Writes results/e3.csv. Usage: python experiments/e3_adaptive.py [--quick]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, csv, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import LJBlockStream, ValidatedSVD  # noqa: E402
U_RND = 2.0 ** -53


def rank_for_tol(A, tol):
    s = np.linalg.svd(A, compute_uv=False)
    cap = tol / (1 + tol)
    return next(r for r in range(1, s.size + 1) if np.sqrt(np.sum(s[r:] ** 2)) <= cap * np.linalg.norm(s[:r]))


def job(args):
    m, tau, cert, seed, moves, check_every = args
    st = LJBlockStream(m, m, seed, gap_ratio=1.0)
    k0 = rank_for_tol(st.A, tau)
    ell = {"summed": 0, "H_k": k0, "H_2k": 2 * k0}[cert]
    cs = ValidatedSVD(st.A.copy(), tol=tau, ell=ell, rmax=k0 + 10)
    steps = moves * 2 * m
    ranks, worst, t0 = [], 0.0, time.perf_counter()
    for t in range(1, steps + 1):
        L, R, eta = st.next_with_error()
        cs.update(L, R, eta=eta, exact=lambda: st.A.copy())
        ranks.append(cs.S.size)
        if t % check_every == 0:
            worst = max(worst, np.linalg.norm(st.A - cs.approx()) / (tau * np.linalg.norm(st.A)))
    secs = time.perf_counter() - t0
    return dict(m=m, tau=tau, cert=cert, seed=seed, k0=k0, steps=steps, refreshes=cs.refreshes,
                mean_rank=float(np.mean(ranks)), max_rank=int(np.max(ranks)),
                max_err_over_tau=worst, secs=secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="*", default=[100, 250, 500, 1000])
    ap.add_argument("--taus", type=float, nargs="*", default=[1e-2, 1e-3, 1e-4])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--moves", type=int, default=3)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    if a.quick:
        a.sizes, a.taus, a.seeds, a.moves = [100], [1e-3], 1, 2
    jobs = [(m, tau, c, s, a.moves, 50) for m in a.sizes for tau in a.taus
            for c in ("summed", "H_k", "H_2k") for s in range(a.seeds)]
    jobs.sort(key=lambda j: -j[0])          # big jobs first for load balance
    os.makedirs("results", exist_ok=True)
    out = "results/e3v.csv" if not a.quick else "results/e3v_quick.csv"
    with Pool(a.procs) as pool, open(out, "w", newline="") as f:
        w = None
        for r in pool.imap_unordered(job, jobs):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader()
            w.writerow(r); f.flush()
            print({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
