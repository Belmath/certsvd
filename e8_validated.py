"""E8: fully validated certificates (Section 6.3 patch) vs the floating-point estimates
used in E2, on 100 x 100 and 250 x 250 LJ blocks, 3000 single-atom moves, seed 0.

Every quantity entering the certificates is enclosed in Arb ball arithmetic at `prec` bits:
the norms delta_t, omega_t, xi_t and ||Rtil_t|| (from the stored doubles via the Gram-trace
identity), the input-representation bound eta_t = gamma_1 ||L_t|| ||M_t|| of each update
d = fl(new - old), and the recursions for B, zeta and H themselves. Bounds are kept as exact
Arb points (upper or lower endpoints of the enclosing balls); nothing is rounded to double
before the final ratios that are reported. Writes results/e8.csv."""
import csv, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from flint import arb, arb_mat, ctx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream, block_update, factored_norm, recompress  # noqa

U_ROUND = 2.0 ** -53            # exact in Arb


def up(x):
    """Exact Arb point >= every element of the ball x."""
    return x.upper()


def gamma1():
    u = arb(U_ROUND)
    return up(u / (1 - u))


def enclose(Xs, Ys, prec):
    """Exact Arb points (lo, hi) with lo <= ||sum_i X_i Y_i^T||_F <= hi."""
    X, Y = np.hstack(Xs), np.hstack(Ys)
    if X.shape[1] == 0:
        return arb(0), arb(0)
    ctx.prec = prec
    Xa, Ya = arb_mat(X.tolist()), arb_mat(Y.tolist())
    GX, GY = Xa.transpose() * Xa, Ya.transpose() * Ya
    s = arb(0)
    for i in range(X.shape[1]):
        for j in range(X.shape[1]):
            s += GX[i, j] * GY[i, j]
    hi2 = s.upper()
    if hi2 < 0:
        raise RuntimeError("negative upper endpoint")
    lo2 = s.lower()
    lo = lo2.sqrt().lower() if lo2 > 0 else arb(0)
    return lo, hi2.sqrt().upper()


def run(m, prec, steps=3000, seed=0):
    st = LJBlockStream(m, m, seed, gap_ratio=1.0)
    A0 = st.A.copy()
    s = np.linalg.svd(A0, compute_uv=False)
    k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * np.linalg.norm(s))
    ell = 2 * k
    ref = CertifiedSVD(A0, rank=k, ells=(ell,))            # floating-point estimates (as in E2)
    # validated state, initialised from the same SVD; initial bounds validated densely
    Uf, sf, Vft = np.linalg.svd(A0, full_matrices=False)
    U, S, V = Uf[:, :k], sf[:k].copy(), Vft[:k].T
    X, Y = Uf[:, k:k + ell] * sf[k:k + ell], Vft[k:k + ell].T
    # zeta_0 >= ||R_0 - X Y^T|| and B_0 >= ||R_0||: enclose dense R_0 = A0 - U S V^T exactly
    R0 = [A0, -(U * S), -X]; R0y = [np.eye(m), V, Y]
    _, zeta = enclose(R0, R0y, prec)
    _, B = enclose([A0, -(U * S)], [np.eye(m), V], prec)
    _, nu0 = enclose([X], [Y], prec)
    H = min(B, up(nu0 + zeta))
    g1 = gamma1()
    eta_ratio = 0.0
    t0 = time.perf_counter()
    for t in range(steps):
        L, Rr, eta_dr = st.next_with_error()   # d = fl(new - old) is L (column move) or Rr (row move)
        ref.update(L, Rr)
        _, nLR = enclose([L], [Rr], prec)       # ||L Rr^T||_F = ||L|| ||Rr|| for one column
        eta = up(g1 * nLR)                      # gamma_1 ||fl(new - old)||, enclosed in Arb
        eta_ratio = max(eta_ratio, float(eta) / eta_dr)   # cross-check with directed rounding
        (U1, S1, V1), (P, lam, Q) = block_update(U, S, V, L, Rr, lambda x: k)
        PL = P * lam
        _, delta = enclose([PL], [Q], prec)
        _, omega = enclose([U * S, L, -(U1 * S1), -PL], [V, Rr, V1, Q], prec)
        Xn, Yn, _, _ = recompress(np.hstack([X, PL]), np.hstack([Y, Q]), ell)
        _, xi = enclose([X, PL, -Xn], [Y, Q, Yn], prec)
        nu_lo, nu_hi = enclose([Xn], [Yn], prec)
        B = up(B + eta + delta + omega)
        zeta = up(zeta + eta + xi + omega)      # input error not tracked in factored form
        H = min(up(H + eta + delta + omega), up(nu_hi + zeta))
        U, S, V, X, Y = U1, S1, V1, Xn, Yn
    secs = time.perf_counter() - t0
    eps = np.linalg.norm(st.A - (U * S) @ V.T)
    c = ref.certificates()
    eps_ref = np.linalg.norm(st.A - ref.approx())
    low = (nu_lo - zeta).lower()
    low = low if low > 0 else arb(0)
    # Reported ratios only: eps is the floating-point true error, used as the denominator.
    return dict(m=m, k=k, prec=prec, steps=steps, B_val=float(B) / eps, H_val=float(H) / eps,
                low_val=float(low) / eps, B_est=c["summed"] / eps_ref,
                H_est=c[f"H{ell}"] / eps_ref, ms_per_step=1e3 * secs / steps,
                valid=bool(arb(eps) * (1 + 1e-12) <= H), max_eta_arb_over_dr=eta_ratio)

if __name__ == "__main__":
    rows = []
    for m, prec in ((100, 53), (100, 128), (250, 128)):
        r = run(m, prec)
        rows.append(r)
        print({a: (float(f"{b:.4g}") if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/e8.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
