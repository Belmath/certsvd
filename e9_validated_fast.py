"""E9: validated certificates in double precision (certsvd.validated) compared with
floating-point estimates (E2) and 128-bit Arb validation (E8), and their cost.

Part A: fixed rank, 3000 single-atom moves, seed 0, l = 2k, sizes 100 and 250
        (same runs as E8) and 1000.
Part B: adaptive rank under tau = 1e-3 on 1000 x 1000 blocks, 6000 moves, 3 seeds:
        validated summed bound (l = 0) vs validated hybrid (l = 2k0).
Writes results/e9a.csv, results/e9b.csv."""
import csv, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream, ValidatedSVD  # noqa: E402

U_RND = 2.0 ** -53
fro = np.linalg.norm


def k_at(A, tol):
    s = np.linalg.svd(A, compute_uv=False)
    return next(r for r in range(1, s.size) if np.sqrt(np.sum(s[r:] ** 2)) <= tol * fro(s))


def part_a(m, steps=3000, seed=0):
    st = LJBlockStream(m, m, seed, gap_ratio=1.0)
    k = k_at(st.A, 1e-3)
    fl = CertifiedSVD(st.A.copy(), rank=k, ells=(2 * k,))
    va = ValidatedSVD(st.A.copy(), rank=k, ell=2 * k)
    tf = tv = 0.0
    for _ in range(steps):
        L, M, eta = st.next_with_error()
        t = time.perf_counter(); fl.update(L, M); tf += time.perf_counter() - t
        t = time.perf_counter(); va.update(L, M, eta=eta); tv += time.perf_counter() - t
    eps_f = fro(st.A - fl.approx()); eps_v = fro(st.A - va.approx())
    c = va.certificates(); cf = fl.certificates()
    assert eps_v <= c["H"] <= c["B"]
    return dict(m=m, k=k, B_val=c["B"] / eps_v, H_val=c["H"] / eps_v, low_val=c["lower"] / eps_v,
                B_float=cf["summed"] / eps_f, H_float=cf[f"H{2*k}"] / eps_f,
                ms_float=1e3 * tf / steps, ms_validated=1e3 * tv / steps)


def part_b(seed, cert, m=1000, tau=1e-3):
    st = LJBlockStream(m, m, seed, gap_ratio=1.0)
    s = np.linalg.svd(st.A, compute_uv=False)
    k0 = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= tau / (1 + tau) * fro(s[:r]))
    va = ValidatedSVD(st.A.copy(), tol=tau, ell=2 * k0 if cert == "hybrid" else 0, rmax=k0 + 10)
    worst, t0 = 0.0, time.perf_counter()
    for t in range(1, 6 * m + 1):
        L, M, eta = st.next_with_error()
        va.update(L, M, eta=eta, exact=lambda: st.A.copy())
        if t % 100 == 0:
            worst = max(worst, fro(st.A - va.approx()) / (tau * fro(st.A)))
    return dict(seed=seed, cert=cert, k0=k0, refreshes=va.refreshes, max_err_over_tau=worst,
                secs=time.perf_counter() - t0)


def dump(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    part = sys.argv[1] if len(sys.argv) > 1 else "a"   # part "b" is exploratory, not in the paper
    if "a" in part:
        rows = [part_a(m) for m in (100, 250, 1000)]
        for r in rows:
            print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
        dump("results/e9a.csv", rows)
    if "b" in part:
        from multiprocessing import Pool
        with Pool(2) as pool:
            rows = pool.starmap(part_b, [(s, c) for s in range(3) for c in ("summed", "hybrid")])
        for r in rows:
            print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
        dump("results/e9b.csv", rows)
