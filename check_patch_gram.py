"""Check of the Section 6.3 patch: validated enclosure of ||Omega_t||_F via the
Gram-trace identity (3), in Arb ball arithmetic at several working precisions.

Omega_t is a tiny difference of large terms, so ||Omega||^2 is a tiny number
obtained from a sum of large Gram products; the question is how much working
precision the enclosure needs to be useful."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from flint import arb, arb_mat, ctx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from certsvd import CertifiedSVD, LJBlockStream, block_update, factored_norm  # noqa: E402


def gram_norm_enclosure(X, Y, prec):
    """Validated [lo, hi] for ||X Y^T||_F from stored doubles, via tr((X^T X)(Y^T Y))."""
    ctx.prec = prec
    Xa, Ya = arb_mat(X.tolist()), arb_mat(Y.tolist())   # exact conversion of doubles
    GX, GY = Xa.transpose() * Xa, Ya.transpose() * Ya
    s = arb(0)
    q = X.shape[1]
    for i in range(q):
        for j in range(q):
            s += GX[i, j] * GY[i, j]
    lo2, hi2 = s.lower(), s.upper()
    lo = float(max(lo2, 0).sqrt().lower()) if lo2 > 0 else 0.0
    if hi2 < 0:
        raise RuntimeError("negative upper endpoint: implementation error")
    hi = float(hi2.sqrt().upper())
    return lo, hi


m = int(sys.argv[1]) if len(sys.argv) > 1 else 100
st = LJBlockStream(m, m, seed=0, gap_ratio=1.0)
s = np.linalg.svd(st.A, compute_uv=False)
k = next(r for r in range(1, m) if np.sqrt(np.sum(s[r:] ** 2)) <= 1e-3 * np.linalg.norm(s))
cs = CertifiedSVD(st.A.copy(), rank=k)
for _ in range(300):                                   # realistic, slightly non-orthogonal state
    cs.update(*st.next())
L, R = st.next()
U0, S0, V0 = cs.U, cs.S, cs.V
(U1, S1, V1), (P, lam, Q) = block_update(U0, S0, V0, L, R, lambda x: k)
X = np.hstack([U0 * S0, L, -(U1 * S1), -(P * lam)])
Y = np.hstack([V0, R, V1, Q])
normA = float(np.linalg.norm(S0))
w_qr = factored_norm([X], [Y])
eps = np.linalg.norm(st.A - (U1 * S1) @ V1.T)          # true error after this step (approx.)
delta = factored_norm([P * lam], [Q])
print(f"m={m}, k={k}, stacked columns q={X.shape[1]}, ||A||={normA:.3e}")
print(f"current QR estimate of ||Omega||       : {w_qr:.3e}  (= {w_qr/normA:.1e} ||A||)")
print(f"typical delta_t (discarded per step)   : {delta:.3e}")
print(f"true error eps_t                       : {eps:.3e}")
print(f"{'precision':>10} {'upper bound on ||Omega||':>26} {'/ ||A||':>10} {'/ delta_t':>10}")
for prec in (53, 80, 106, 128, 160, 212):
    lo, hi = gram_norm_enclosure(X, Y, prec)
    print(f"{prec:>7} bit {hi:>26.3e} {hi/normA:>10.1e} {hi/delta:>10.1e}")
