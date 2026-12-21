"""Validated certificates in double precision (no multiprecision).

All matrices are the exact real matrices represented by the stored double factors
(Section 6.3). The step defect

    Omega_t = Ahat_{t-1} + L M^T - Ahat_t - D_t

is bounded *structurally*: with Ubar = [U, Q_L], Vbar = [V, Q_M], the exact core
K = diag(S) + [P; C_L][Q; C_M]^T and the stored core SVD W Sigma Z^T,

    Omega_t = (L M^T - Lhat Mhat^T)                         (projection residuals)
            + Ubar (K - Khat) Vbar^T + Ubar (Khat - W Sigma Z^T) Vbar^T   (core)
            + Ubar W Sigma Z^T Vbar^T - Un Sigma Vn^T            (forming Un, Vn)

where Lhat = U P + Q_L C_L, Mhat = V Q + Q_M C_M, Khat = fl(K), Un = fl(Ubar W),
Vn = fl(Vbar Z). Each piece is small by construction, so the standard bounds
|fl(AB) - AB| <= gamma_n |A||B| (Higham, Ch. 3) give a rigorous bound of order
u ||A|| without cancellation. Norms of near-orthonormal factorizations
X diag(s) Y^T are enclosed through the orthogonality defects of X and Y.

Rigour of the scalar layer (no safety factors):
  * Frobenius norms. numpy's norm(A) is sqrt(x.dot(x)) on the flattened array: an
    unscaled sum of N squares (any order, blocking or FMA) followed by a correctly
    rounded sqrt. With s = sum x_i^2 and computed c = fl(sqrt(fl(s))):
        s_hat <= c^2/(1-u)^2,  s <= (s_hat + N*eta_min)/(1-gamma_N)
    (and symmetric lower bounds), where eta_min = 2^-1074 covers underflow in the
    squares. fro_enclose() evaluates these with directed rounding.
  * Scalar arithmetic. Every +, *, /, sqrt combining bounds is followed by one step
    up (or down) with math.nextafter. Round-to-nearest errs by at most half an ulp,
    so the stepped result is a guaranteed upper (lower) bound; all combined
    quantities are non-negative, so monotonicity propagates the bounds.
Assumptions: IEEE double, round to nearest, no overflow (checked: inf raises).
"""
from __future__ import annotations

import math

import numpy as np

U_RND = 2.0 ** -53
ETA_MIN = 2.0 ** -1074


def check_gradual_underflow() -> None:
    """Refuse to run if subnormal numbers are flushed to zero (FTZ/DAZ), in Python or numpy.

    The input-difference bound (exact subnormal differences) and the underflow term of
    Lemma 6.9 both rely on IEEE 754 gradual underflow.
    """
    tiny = 2.0 ** -1022                                   # smallest normal number
    x = np.array([1.5 * tiny, ETA_MIN]); y = np.array([tiny, 0.0])
    ok = (1.5 * tiny - tiny == 0.5 * tiny and ETA_MIN > 0
          and np.array_equal(x - y, np.array([0.5 * tiny, ETA_MIN]))
          and float(np.dot(x[1:], np.array([1.0]))) == ETA_MIN)
    if not ok:
        raise RuntimeError("subnormal numbers are flushed to zero; validated bounds need "
                           "IEEE 754 gradual underflow")


check_gradual_underflow()
INF = math.inf
__all__ = ["ValidatedSVD", "validated_block_update", "factor_norm_bounds", "gam_up",
           "fro_enclose", "input_error_bound"]


# ---------------------------------------------------------- directed rounding
def ru(x: float) -> float:
    """Next double above x: a guaranteed upper bound for a round-to-nearest result."""
    if not math.isfinite(x):
        raise OverflowError("non-finite value in a validated bound")
    return math.nextafter(x, INF)


def rd(x: float) -> float:
    """Next double below x, clipped at 0 (all quantities here are non-negative)."""
    return max(math.nextafter(x, -INF), 0.0)


def add_up(*xs) -> float:
    acc = 0.0
    for x in xs:
        acc = ru(acc + float(x))
    return acc


def mul_up(*xs) -> float:
    acc = 1.0
    for x in xs:
        acc = ru(acc * float(x))
    return acc


def mul_dn(*xs) -> float:
    acc = 1.0
    for x in xs:
        acc = rd(acc * float(x))
    return acc


def div_up(a, b) -> float:
    return ru(float(a) / float(b))


def div_dn(a, b) -> float:
    return rd(float(a) / float(b))


def sqrt_up(x) -> float:
    return ru(math.sqrt(x))


def sqrt_dn(x) -> float:
    return rd(math.sqrt(max(x, 0.0)))


def gam_up(n: int) -> float:
    """Upper bound on gamma_n = n u / (1 - n u). n*u and 1 - n*u are exact for n < 2^52."""
    return div_up(n * U_RND, 1.0 - n * U_RND)


def gam_dn(n: int) -> float:
    return div_dn(n * U_RND, 1.0 - n * U_RND)


# ------------------------------------------------------------- norm enclosure
def fro_enclose(A):
    """Validated [lo, hi] for ||A||_F of the stored array A (see module docstring)."""
    A = np.asarray(A, dtype=float)
    N = A.size
    if N == 0:
        return 0.0, 0.0
    c = float(np.linalg.norm(A))
    if not math.isfinite(c):
        raise OverflowError("overflow in norm evaluation")
    one_m_u = 1.0 - U_RND                         # exact
    s_hat_hi = div_up(div_up(mul_up(c, c), one_m_u), one_m_u)
    s_hi = div_up(add_up(s_hat_hi, N * ETA_MIN), rd(1.0 - gam_up(N)))
    s_hat_lo = div_dn(div_dn(mul_dn(c, c), ru(1.0 + 2 * U_RND)), ru(1.0 + 2 * U_RND))
    s_lo = div_dn(max(s_hat_lo - ru(N * ETA_MIN), 0.0), ru(1.0 + gam_up(N)))
    return sqrt_dn(s_lo), sqrt_up(s_hi)


def fro_up(A) -> float:
    return fro_enclose(A)[1]


def fro_lo(A) -> float:
    return fro_enclose(A)[0]


def input_error_bound(old, new, other=None) -> float:
    """Upper bound on ||E||_F for an update factor d = fl(new - old) (Section 6.3).

    ``old`` and ``new`` are stored doubles, so new - old is the exact update. IEEE 754
    subtraction is correctly rounded: fl(a - b) = (a - b)(1 + delta), |delta| <= u,
    however much cancellation occurs (if a and b are close, Sterbenz's lemma even
    makes it exact). This holds for every finite result, subnormal ones included: with
    gradual underflow a subnormal difference of two doubles is exact. It fails under
    flush-to-zero, which ``check_gradual_underflow`` rules out, and on overflow, which
    raises below. Hence |d - (new - old)| <= u|new - old| <= gamma_1 |d|
    componentwise, and ||E||_F <= gamma_1 ||d||_F, multiplied by ||other||_F when the
    other rank-one factor is not a unit vector. This bound is tighter than
    gamma_1 (|old| + |new|), by a factor of about 100 on the LJ streams.
    """
    d = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)   # the same fl(new - old) as applied
    if not np.all(np.isfinite(d)):
        raise FloatingPointError("non-finite input difference (overflow)")
    bound = mul_up(gam_up(1), fro_up(d))
    return bound if other is None else mul_up(bound, fro_up(other))


def orth_defect_up(X) -> float:
    """Upper bound on ||X^T X - I||_F (>= ||X^T X - I||_2); eq. (thetaX) of the paper.

    Uses |fl(X^T X) - X^T X| <= gamma_m |X|^T |X| and || |X|^T |X| ||_F <= ||X||_F^2.
    Frobenius norms are essential: || |X|^T |X| ||_2 can exceed ||X||_2^2 by a factor q."""
    if X.shape[1] == 0:
        return 0.0
    G = X.T @ X - np.eye(X.shape[1])          # fl(fl(X^T X) - I)
    nX = fro_up(X)
    return add_up(div_up(fro_up(G), 1.0 - U_RND), mul_up(gam_up(X.shape[0]), nX, nX))


def factor_norm_bounds(X, s, Y):
    """Enclosure [lo, hi] of ||X diag(s) Y^T||_F using the orthogonality defects of X, Y."""
    if s.size == 0:
        return 0.0, 0.0
    tx, ty = orth_defect_up(X), orth_defect_up(Y)
    s_lo, s_hi = fro_enclose(s)
    hi = mul_up(s_hi, sqrt_up(mul_up(add_up(1.0, tx), add_up(1.0, ty))))
    if tx < 1 and ty < 1:
        lo = mul_dn(s_lo, sqrt_dn(mul_dn(rd(1.0 - tx), rd(1.0 - ty))))
    else:
        lo = 0.0
    return lo, hi


def _complement(B, W, tol):
    P = B.T @ W
    Wp = W - B @ P
    corr = B.T @ Wp
    Wp -= B @ corr
    P += corr
    Uw, sw, _ = np.linalg.svd(Wp, full_matrices=False)
    Qc = Uw[:, sw > tol]
    return P, Qc, Qc.T @ Wp


def _proj_residual_up(Wfull, B, P, Qc, C):
    """Upper bound on ||W - B P - Qc C||_F (exact real residual of the stored factors)."""
    r = Wfull - B @ P - Qc @ C
    n_in = max(B.shape[1], Qc.shape[1]) + 2
    return add_up(fro_up(r), mul_up(gam_up(n_in), add_up(fro_up(Wfull), mul_up(fro_up(B), fro_up(P)),
                                                         mul_up(fro_up(Qc), fro_up(C)))))


def validated_block_update(U, S, V, L, M, tol_rel=1e-13):
    """Block update of U diag(S) V^T by L M^T. Returns (Un, Sig, Vn, omega_plus): the full
    (untruncated) factors and a rigorous bound on ||U S V^T + L M^T - Un Sig Vn^T||_F.
    Any split of (Un, Sig, Vn) into kept and discarded columns is exact."""
    scale = max(np.linalg.norm(L), np.linalg.norm(M), S[0] if S.size else 0.0, 1e-300)
    tol = tol_rel * scale
    P, QL, CL = _complement(U, L, tol)
    Qm, QM, CM = _complement(V, M, tol)
    k = S.size
    Ub, Vb = np.hstack([U, QL]), np.hstack([V, QM])
    Bl, Br = np.vstack([P, CL]), np.vstack([Qm, CM])
    Kh = Bl @ Br.T
    Kh[:k, :k] += np.diag(S)
    W, Sig, Zt = np.linalg.svd(Kh, full_matrices=False)
    Z = Zt.T
    Un, Vn = Ub @ W, Vb @ Z
    r = Kh.shape[0]
    # (1) projection residuals: L M^T - Lhat Mhat^T = rL M^T + L rM^T - rL rM^T
    rL = _proj_residual_up(L, U, P, QL, CL)
    rM = _proj_residual_up(M, V, Qm, QM, CM)
    nL, nM = fro_up(L), fro_up(M)
    t1 = add_up(mul_up(rL, nM), mul_up(nL, rM), mul_up(rL, rM))
    # (2) core: ||K - Khat|| + ||Khat - W Sig Z^T||
    FK = mul_up(gam_up(Bl.shape[1] + 1), add_up(fro_up(S), mul_up(fro_up(Bl), fro_up(Br))))
    Esvd = Kh - (W * Sig) @ Zt
    ES = add_up(fro_up(Esvd), mul_up(gam_up(r + 3), add_up(fro_up(Kh), mul_up(fro_up(W), fro_up(Sig), fro_up(Z)))))
    nUb, nVb = fro_up(Ub), fro_up(Vb)
    t2 = mul_up(nUb, nVb, add_up(FK, ES))
    # (3) forming Un = fl(Ub W), Vn = fl(Vb Z)
    # The core may be rectangular.  The two factor-formation products
    # have different inner dimensions: cols(Ub) and cols(Vb), respectively.
    rU = Ub.shape[1]
    rV = Vb.shape[1]
    FU = mul_up(gam_up(rU), nUb, fro_up(W))
    FV = mul_up(gam_up(rV), nVb, fro_up(Z))
    smax = float(Sig[0]) if Sig.size else 0.0       # stored value: exact
    nUW = add_up(fro_up(Un), FU)
    nVZ = add_up(fro_up(Vn), FV)
    t3 = mul_up(smax, add_up(mul_up(FU, nVZ), mul_up(nUW, FV), mul_up(FU, FV)))
    omega = add_up(t1, t2, t3)
    return Un, Sig, Vn, omega


class ValidatedSVD:
    """Certified incremental truncated SVD with rigorous double-precision certificates.

    rank: fixed retained rank, or None with tol for adaptive rank (validated test (4)).
    ell: tracking rank (0 disables tracking). Updates: A <- A + L M^T + E, where
    ``eta`` is a scalar upper bound on ||E||_F.

    Scope: this validated implementation supports only scalar compression/input-error
    bounds. It does not accept a factored error ``E = Xe @ Ye.T``. The non-validated
    ``CertifiedSVD`` implementation in ``certify.py`` supports that factored interface.
    """

    def __init__(self, A0, rank=None, tol=None, ell=0, rmax=50):
        if (rank is None) == (tol is None):
            raise ValueError("give exactly one of rank, tol")
        self.rank, self.tol, self.ell, self.rmax = rank, tol, ell, rmax
        self.refreshes = 0
        self._init(A0)

    # ---------------------------------------------------------------- init
    def _init(self, A0):
        m, n = A0.shape
        Uf, sf, Vft = np.linalg.svd(A0, full_matrices=False)
        if self.rank is not None:
            k = self.rank
        else:
            cap = self.tol / (1 + self.tol)
            k = next((r for r in range(1, min(self.rmax, sf.size) + 1)
                      if np.sqrt(np.sum(sf[r:] ** 2)) <= cap * np.linalg.norm(sf[:r])), self.rmax)
        self.U, self.S, self.V = Uf[:, :k], sf[:k].copy(), Vft[:k].T
        ell = self.ell
        self.W, self.s, self.Z = Uf[:, k:k + ell], sf[k:k + ell].copy(), Vft[k:k + ell].T
        # dense validated initial bounds: B0 >= ||A0 - Ahat0||, zeta0 >= ||A0 - Ahat0 - Rtil0||
        R0 = A0 - (self.U * self.S) @ self.V.T
        e0 = mul_up(gam_up(k + 2), add_up(fro_up(A0), mul_up(fro_up(self.U), fro_up(self.S), fro_up(self.V))))
        self.B = add_up(fro_up(R0), e0)
        if ell:
            R1 = R0 - (self.W * self.s) @ self.Z.T
            e1 = add_up(e0, mul_up(gam_up(ell + 2), add_up(fro_up(R0), mul_up(fro_up(self.W), fro_up(self.s),
                                                                                 fro_up(self.Z)))))
            self.zeta = add_up(fro_up(R1), e1)
            self.nu_lo, self.nu_hi = factor_norm_bounds(self.W, self.s, self.Z)
            self.H = min(self.B, add_up(self.nu_hi, self.zeta))
        else:
            self.zeta = self.nu_lo = self.nu_hi = 0.0
            self.H = self.B

    # --------------------------------------------------------------- update
    def _track(self, Pd, lam, Qd, eta_hat, omega):
        """Tracker step for discarded part Pd diag(lam) Qd^T; returns new state (not committed)."""
        if not self.ell:
            return None
        Wn, sn, Zn, psi = validated_block_update(self.W, self.s, self.Z, Pd * lam, Qd)
        ell = min(self.ell, sn.size)
        _, tail_hi = factor_norm_bounds(Wn[:, ell:], sn[ell:], Zn[:, ell:])
        xi = add_up(tail_hi, psi)
        W, s, Z = Wn[:, :ell], sn[:ell], Zn[:, :ell]
        nlo, nhi = factor_norm_bounds(W, s, Z)
        zeta = add_up(self.zeta, eta_hat, xi, omega)
        return W, s, Z, zeta, nlo, nhi

    def update(self, L, M, eta=0.0, exact=None):
        """Apply A <- A + L M^T + E using a scalar bound ``eta >= ||E||_F``.

        ``E`` is accounted for in the certificates through its norm bound; its
        factorization, if known, is not retained or used by this validated path.
        Factored compression-error tracking is currently available only in
        ``CertifiedSVD.update(..., E_fac=(Xe, Ye))``.
        """
        Un, Sig, Vn, omega = validated_block_update(self.U, self.S, self.V, L, M)
        H0, B0 = self.H, self.B
        cands = [min(self.rank, Sig.size)] if self.rank is not None else self._candidates(Sig, H0 + eta)
        for k in cands:
            _, d_hi = factor_norm_bounds(Un[:, k:], Sig[k:], Vn[:, k:])
            tr = self._track(Un[:, k:], Sig[k:], Vn[:, k:], eta, omega)
            B = add_up(B0, eta, d_hi, omega)
            T = add_up(tr[5], tr[3]) if tr else INF
            H = min(add_up(H0, eta, d_hi, omega), T)
            if self.tol is not None:
                a_lo, _ = factor_norm_bounds(Un[:, :k], Sig[:k], Vn[:, :k])
                if not H <= self._cap_dn(a_lo):
                    continue
            self.U, self.S, self.V = Un[:, :k], Sig[:k], Vn[:, :k]
            self.B, self.H = B, H
            if tr:
                self.W, self.s, self.Z, self.zeta, self.nu_lo, self.nu_hi = tr
            return k
        if exact is None:
            raise RuntimeError("tolerance not certified and no exact() given")
        self.refreshes += 1
        self._init(exact())
        if self.tol is not None:
            a_lo, _ = factor_norm_bounds(self.U, self.S, self.V)
            if not self.H <= self._cap_dn(a_lo):
                raise RuntimeError("tolerance not certified at rmax after recomputation")
        return self.S.size

    def _cap_dn(self, a_lo):
        """Lower bound on tau/(1+tau) * a_lo, so the test H <= (.) is rigorous."""
        return mul_dn(div_dn(self.tol, ru(1.0 + self.tol)), a_lo)

    def _candidates(self, Sig, h):
        cap = self.tol / (1 + self.tol)
        kmax = min(self.rmax, Sig.size)
        for k in range(1, kmax + 1):
            if h + np.sqrt(np.sum(Sig[k:] ** 2)) <= cap * np.linalg.norm(Sig[:k]):
                # The preliminary estimate only chooses the first candidate.
                # Certification is not assumed monotone in k, so test every
                # larger admissible rank before declaring failure/refreshing.
                return list(range(k, kmax + 1))
        return []

    # ---------------------------------------------------------------- query
    def approx(self):
        return (self.U * self.S) @ self.V.T

    def certificates(self):
        return dict(B=self.B, H=self.H, T=self.nu_hi + self.zeta if self.ell else np.inf,
                    lower=max(self.nu_lo - self.zeta, 0.0))
