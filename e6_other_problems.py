"""E6: two further problem families.

(a) Coulomb-type 1/r kernel blocks with single-atom moves (smoother than LJ):
    tightness at fixed rank (sizes 250, 1000; 3 seeds; 3 moves per atom) and
    recompressions under tau = 1e-3 (size 1000; summed vs hybrid l = 2k).
(b) Snapshots of viscous Burgers' equation appended column by column, the setting of
    incremental POD (Fareed-Singler 2020): A_t holds the first t snapshots and zeros.
    Tightness at fixed rank and recompressions under tau = 1e-4 and 1e-6.
Writes results/e6_coulomb.csv and results/e6_burgers.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream, burgers_snapshots  # noqa: E402

fro = np.linalg.norm


def rank_rel(A, tol):
    s = np.linalg.svd(A, compute_uv=False)
    return next(r for r in range(1, s.size + 1) if np.sqrt(np.sum(s[r:] ** 2)) <= tol * fro(s))


def coulomb_fixed(args):
    m, seed = args
    st = LJBlockStream(m, m, seed, gap_ratio=1.0, kernel="coulomb")
    k = rank_rel(st.A, 1e-3)
    cs = CertifiedSVD(st.A.copy(), rank=k, ells=(k, 2 * k))
    for _ in range(6 * m):
        cs.update(*st.next())
    eps = fro(st.A - cs.approx()); c = cs.certificates()
    assert eps <= c[f"H{2*k}"] * (1 + 1e-9)
    return dict(part="fixed", m=m, seed=seed, k=k, B=c["summed"] / eps, H_k=c[f"H{k}"] / eps,
                H_2k=c[f"H{2*k}"] / eps, low_2k=c[f"low{2*k}"] / eps)


def coulomb_adaptive(args):
    m, seed, cert = args
    st = LJBlockStream(m, m, seed, gap_ratio=1.0, kernel="coulomb")
    s = np.linalg.svd(st.A, compute_uv=False); tau = 1e-3
    k0 = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= tau / (1 + tau) * fro(s[:r]))
    cs = CertifiedSVD(st.A.copy(), tol=tau, ells=(2 * k0,) if cert == "H_2k" else (),
                      select_with=2 * k0 if cert == "H_2k" else "summed", rmax=k0 + 10)
    worst, t0 = 0.0, time.perf_counter()
    for t in range(1, 6 * m + 1):
        cs.update(*st.next(), exact=lambda: st.A.copy())
        if t % 50 == 0:
            worst = max(worst, fro(st.A - cs.approx()) / (tau * fro(st.A)))
    return dict(part="adaptive", m=m, seed=seed, cert=cert, k0=k0, refreshes=cs.refreshes,
                max_err_over_tau=worst, secs=time.perf_counter() - t0)


def burgers():
    S = burgers_snapshots(nx=400, nsnap=800)
    nx, ns = S.shape
    rows = []
    # fixed rank: A_0 holds the first 10 snapshots
    for k in (10, 20):
        A0 = np.zeros_like(S); A0[:, :10] = S[:, :10]
        cs = CertifiedSVD(A0, rank=k, ells=(k, 2 * k, 4 * k))
        A = A0.copy()
        for j in range(10, ns):
            L = S[:, j:j + 1]; R = np.zeros((ns, 1)); R[j, 0] = 1.0
            A[:, j] = S[:, j]
            cs.update(L, R)
        eps = fro(A - cs.approx()); c = cs.certificates()
        rows.append(dict(part="fixed", k=k, rel_err=eps / fro(A), B=c["summed"] / eps,
                         H_k=c[f"H{k}"] / eps, H_2k=c[f"H{2*k}"] / eps, H_4k=c[f"H{4*k}"] / eps,
                         low_2k=c[f"low{2*k}"] / eps))
        print(rows[-1], flush=True)
    for tau in (1e-4, 1e-6):
        for cert in ("summed", "H_2k"):
            A = np.zeros_like(S); A[:, :10] = S[:, :10]
            k0 = 10
            cs = CertifiedSVD(A.copy(), tol=tau, ells=(40,) if cert == "H_2k" else (),
                              select_with=40 if cert == "H_2k" else "summed", rmax=60)
            ranks, worst = [], 0.0
            for j in range(10, ns):
                L = S[:, j:j + 1]; R = np.zeros((ns, 1)); R[j, 0] = 1.0
                A[:, j] = S[:, j]
                cs.update(L, R, exact=lambda: A.copy())
                ranks.append(cs.S.size)
                worst = max(worst, fro(A - cs.approx()) / (tau * fro(A)))
            rows.append(dict(part="adaptive", tau=tau, cert=cert, refreshes=cs.refreshes,
                             mean_rank=float(np.mean(ranks)), max_rank=int(max(ranks)),
                             max_err_over_tau=worst))
            print(rows[-1], flush=True)
    return rows


def dump(path, rows):
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    jobs_a = [(m, s, c) for m in (1000,) for s in range(3) for c in ("summed", "H_2k")]
    jobs_f = [(m, s) for m in (1000, 250) for s in range(3)]
    with Pool(2) as pool:
        res = pool.map(coulomb_adaptive, jobs_a) + pool.map(coulomb_fixed, jobs_f)
    for r in res:
        print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    dump("results/e6_coulomb.csv", res)
    dump("results/e6_burgers.csv", burgers())
