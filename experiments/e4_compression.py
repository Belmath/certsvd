"""E4: two-level compression of dense updates.

A 500 x 500 LJ block; at each of 40 frames every atom of the first cell moves by a
Gaussian displacement (sd 0.01), so the exact update Delta_t is dense. Delta_t is
compressed to rank p before it is applied, in two ways:
  tsvd  truncated SVD of Delta_t at relative tolerance theta; the tail E_t is known in
        factored form and is tracked exactly (Remark 6.8, first case);
  rand  randomized range finder of the same rank p plus oversampling 10 and one power
        iteration; ||E_t|| is computed and added as a scalar (Remark 6.8, second case).
Fixed retained rank k (relative error 1e-3). Writes results/e4.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, lj_block  # noqa: E402

fro = np.linalg.norm


def rand_range(D, p, rng, power=1):
    Om = rng.standard_normal((D.shape[1], p))
    Q, _ = np.linalg.qr(D @ Om)
    for _ in range(power):
        Q, _ = np.linalg.qr(D @ (D.T @ Q))
    return Q


rows = []
for seed in range(3):
    for theta in (1e-2, 1e-3):
        for mode in ("tsvd", "rand"):
            rng = np.random.default_rng(seed)
            m = 500
            side = (m / 0.8) ** (1 / 3)
            X = side * rng.random((m, 3)); Y = side * rng.random((m, 3)); Y[:, 0] += 2 * side
            A = lj_block(X, Y)
            s = np.linalg.svd(A, compute_uv=False)
            k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * fro(s))
            cs = CertifiedSVD(A.copy(), rank=k, ells=(k, 2 * k))
            frng = np.random.default_rng(1000 + seed)       # same motion for both modes
            ps, tcomp, etas = [], 0.0, 0.0
            for f in range(40):
                Xn = X + 0.01 * frng.standard_normal(X.shape)
                D = lj_block(Xn, Y) - lj_block(X, Y); X = Xn; A = A + D
                t0 = time.perf_counter()
                Ud, sd, Vdt = np.linalg.svd(D, full_matrices=False)
                nD = fro(sd)
                p = next(r for r in range(1, sd.size) if np.sqrt(np.sum(sd[r:] ** 2)) <= theta * nD)
                if mode == "tsvd":
                    L, R, Ef = Ud[:, :p] * sd[:p], Vdt[:p].T, (Ud[:, p:] * sd[p:], Vdt[p:].T)
                    tcomp += time.perf_counter() - t0
                    cs.update(L, R, E_fac=Ef)
                    etas += np.sqrt(np.sum(sd[p:] ** 2))
                else:
                    t0 = time.perf_counter()
                    Q = rand_range(D, p + 10, rng)
                    Rm = D.T @ Q
                    eta = fro(D - Q @ Rm.T)
                    tcomp += time.perf_counter() - t0
                    cs.update(Q, Rm, eta=eta)
                    etas += eta
                ps.append(p)
            eps = fro(A - cs.approx()); c = cs.certificates()
            assert eps <= c[f"H{2*k}"] * (1 + 1e-9)
            row = dict(seed=seed, theta=theta, mode=mode, k=k, mean_p=float(np.mean(ps)),
                       ms_compress=1e3 * tcomp / 40, eta_sum_over_eps=etas / eps,
                       B=c["summed"] / eps, H_k=c[f"H{k}"] / eps, H_2k=c[f"H{2*k}"] / eps,
                       low_2k=c[f"low{2*k}"] / eps)
            rows.append(row)
            print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
os.makedirs("results", exist_ok=True)
with open("results/e4.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
