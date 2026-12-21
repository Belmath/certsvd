"""E5 (validated): cost per update and per recomputation with the rigorous
double-precision certificates (certsvd.validated), single-threaded BLAS.

  raw        block update only, no certificate
  certified  ValidatedSVD without tracking (validated summed bound)
  track_l    ValidatedSVD with tracking rank l in {k, 2k, 4k}
  refresh    full SVD plus validated initial bounds (ValidatedSVD._init), i.e. one recomputation
break_even = refresh time / (extra time per update of tracking over certified).
Writes results/e5v.csv."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import csv, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import LJBlockStream, ValidatedSVD, block_update  # noqa: E402

U_RND = 2.0 ** -53


def main(sizes=(100, 250, 500, 1000, 2000), steps=400, warm=50):
    rows = []
    for m in sizes:
        st = LJBlockStream(m, m, seed=0, gap_ratio=1.0)
        A0 = st.A.copy()
        s = np.linalg.svd(A0, compute_uv=False)
        k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * np.linalg.norm(s))
        ups = [st.next_with_error() for _ in range(warm + steps)]
        etas = [eta for _, _, eta in ups]
        updates = [(L, M) for L, M, _ in ups]

        def run_raw():
            U, sv, Vt = np.linalg.svd(A0, full_matrices=False)
            U, S, V = U[:, :k], sv[:k], Vt[:k].T
            for L, M in updates[:warm]:
                (U, S, V), _ = block_update(U, S, V, L, M, lambda x: k)
            t = time.perf_counter()
            for L, M in updates[warm:]:
                (U, S, V), _ = block_update(U, S, V, L, M, lambda x: k)
            return time.perf_counter() - t

        def run_val(ell):
            vs = ValidatedSVD(A0, rank=k, ell=ell)
            for (L, M), e in zip(updates[:warm], etas[:warm]):
                vs.update(L, M, eta=e)
            t = time.perf_counter()
            for (L, M), e in zip(updates[warm:], etas[warm:]):
                vs.update(L, M, eta=e)
            return time.perf_counter() - t

        res = {"raw": np.median([run_raw() for _ in range(3)]) / steps,
               "certified": np.median([run_val(0) for _ in range(3)]) / steps}
        for mult in (1, 2, 4):
            res[f"track_{mult}k"] = np.median([run_val(mult * k) for _ in range(3)]) / steps
        vs = ValidatedSVD(A0, rank=k, ell=2 * k)
        ts = []
        for _ in range(3):
            t = time.perf_counter(); vs._init(A0); ts.append(time.perf_counter() - t)
        res["refresh"] = float(np.median(ts))
        ts = []
        for _ in range(3):
            t = time.perf_counter(); np.linalg.svd(A0, full_matrices=False); ts.append(time.perf_counter() - t)
        res["svd_only"] = float(np.median(ts))
        row = dict(m=m, k=k, **{f"ms_{key}": 1e3 * v for key, v in res.items()})
        for mult in (1, 2, 4):
            extra = res[f"track_{mult}k"] - res["certified"]
            row[f"break_even_{mult}k"] = res["refresh"] / extra if extra > 0 else float("inf")
        rows.append(row)
        print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/e5v.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
