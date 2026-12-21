import numpy as np
import pytest

from certsvd import (CertifiedSVD, LJBlockStream, block_update, entry_update_stream,
                     factored_norm, recompress)

fro = np.linalg.norm


def rand_lowrank(rng, m, n, r, noise=0.0):
    return rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) + noise * rng.standard_normal((m, n))


# ---------------------------------------------------------------- core
@pytest.mark.parametrize("p", [1, 3])
def test_block_update_exact(p):
    rng = np.random.default_rng(0)
    A = rand_lowrank(rng, 30, 20, 5, 1e-3)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    U, S, V = U[:, :5], s[:5], Vt[:5].T
    L, R = rng.standard_normal((30, p)), rng.standard_normal((20, p))
    (U1, S1, V1), (P, lam, Q) = block_update(U, S, V, L, R, lambda s: s.size)
    C = (U * S) @ V.T + L @ R.T
    assert fro((U1 * S1) @ V1.T - C) <= 1e-13 * fro(C)
    assert fro(U1.T @ U1 - np.eye(S1.size)) < 1e-13
    assert fro(V1.T @ V1 - np.eye(S1.size)) < 1e-13


def test_update_inside_span_adds_no_direction():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.standard_normal((25, 4)))
    V, _ = np.linalg.qr(rng.standard_normal((18, 4)))
    S = np.array([4.0, 3.0, 2.0, 1.0])
    L, R = U @ rng.standard_normal((4, 1)), V @ rng.standard_normal((4, 1))
    (U1, S1, V1), _ = block_update(U, S, V, L, R, lambda s: s.size)
    assert S1.size == 4
    assert fro((U1 * S1) @ V1.T - ((U * S) @ V.T + L @ R.T)) < 1e-13


def test_truncation_split_is_exact():
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((25, 4)))
    V, _ = np.linalg.qr(rng.standard_normal((18, 4)))
    S = np.array([4.0, 3.0, 2.0, 1.0])
    L, R = rng.standard_normal((25, 2)), rng.standard_normal((18, 2))
    (U1, S1, V1), (P, lam, Q) = block_update(U, S, V, L, R, lambda s: 3)
    C = (U * S) @ V.T + L @ R.T
    assert fro((U1 * S1) @ V1.T + (P * lam) @ Q.T - C) < 1e-12 * fro(C)
    assert np.isclose(fro(lam), fro((P * lam) @ Q.T))


def test_recompress_and_factored_norm():
    rng = np.random.default_rng(3)
    X, Y = rng.standard_normal((30, 6)), rng.standard_normal((20, 6))
    G = X @ Y.T
    X2, Y2, xi, kept = recompress(X, Y, 3)
    s = np.linalg.svd(G, compute_uv=False)
    assert np.isclose(xi, np.sqrt(np.sum(s[3:] ** 2)))
    assert np.isclose(kept, fro(X2 @ Y2.T))
    assert np.isclose(factored_norm([X, -X2], [Y, Y2]), xi)


# ------------------------------------------------------- certificates
def run_stream(cs, A, updates, steps):
    rows = []
    for _ in range(steps):
        L, R = next(updates)
        A = A + L @ R.T
        cs.update(L, R)
        rows.append((fro(A - cs.approx()), cs.certificates()))
    return rows


def test_theorem_6_1_on_entry_stream():
    A0, ups = entry_update_stream(seed=4)
    cs = CertifiedSVD(A0, rank=5, ells=(3, 10, 40))
    for eps, c in run_stream(cs, A0.copy(), ups, 400):
        assert eps <= c["summed"] * (1 + 1e-10)
        for ell in (3, 10, 40):
            assert c[f"low{ell}"] <= eps * (1 + 1e-9) + 1e-12      # (ii) lower
            assert eps <= c[f"T{ell}"] * (1 + 1e-9) + 1e-12        # (ii) upper
            assert eps <= c[f"H{ell}"] * (1 + 1e-9) + 1e-12        # (iii)
            assert c[f"H{ell}"] <= c["summed"] * (1 + 1e-12)       # (iii) dominance
    # full tracking (ell = n = 40) is exact
    assert abs(c["T40"] - eps) <= 1e-8 * eps


def test_full_tracking_is_exact_lj():
    st = LJBlockStream(40, 30, seed=5)
    cs = CertifiedSVD(st.A.copy(), rank=6, ells=(30,))
    for _ in range(300):
        L, R = st.next()
        cs.update(L, R)
    eps = fro(st.A - cs.approx())
    assert abs(cs.certificates()["T30"] - eps) <= 1e-8 * eps


def test_2x2_examples():
    a = 0.3
    for sign, expected in ((+1, 2 * a), (-1, 0.0)):
        cs = CertifiedSVD(np.diag([1.0, 0.0]), rank=1, ells=(1,))
        A = np.diag([1.0, 0.0])
        for d in (a, sign * a):
            L, R = np.diag([0.0, d]), np.eye(2)
            A = A + L @ R.T
            cs.update(L, R)
        eps = fro(A - cs.approx())
        assert np.isclose(eps, expected, atol=1e-14)
        assert np.isclose(cs.B, 2 * a)
        assert np.isclose(cs.certificates()["H1"], expected, atol=1e-14)


def test_adaptive_never_violates_tolerance():
    st = LJBlockStream(40, 30, seed=6)
    tau = 2e-3
    cs = CertifiedSVD(st.A.copy(), tol=tau, ells=(8,), select_with=8, rmax=20)
    for _ in range(400):
        L, R = st.next()
        info = cs.update(L, R, exact=lambda: st.A.copy())
        assert info.certified_ok
        assert fro(st.A - cs.approx()) <= tau * fro(st.A) * (1 + 1e-9)


def test_compressed_updates_factored_and_scalar():
    from certsvd import lj_block
    rng = np.random.default_rng(8)
    X = 4 * rng.random((40, 3)); Y = 4 * rng.random((30, 3)) + np.array([8.0, 0, 0])
    A = lj_block(X, Y)
    for mode in ("factored", "scalar"):
        cs = CertifiedSVD(A.copy(), rank=6, ells=(12,))
        At, Xc = A.copy(), X.copy()
        for _ in range(20):
            Xn = Xc + 0.01 * rng.standard_normal(Xc.shape)
            D = lj_block(Xn, Y) - lj_block(Xc, Y); Xc = Xn; At = At + D
            Ud, sd, Vdt = np.linalg.svd(D, full_matrices=False)
            p = 4
            L, R = Ud[:, :p] * sd[:p], Vdt[:p].T
            if mode == "factored":
                cs.update(L, R, E_fac=(Ud[:, p:] * sd[p:], Vdt[p:].T))
            else:
                cs.update(L, R, eta=float(np.sqrt(np.sum(sd[p:] ** 2))))
            eps = fro(At - cs.approx()); c = cs.certificates()
            assert eps <= c["summed"] * (1 + 1e-9)
            assert eps <= c["H12"] * (1 + 1e-9) + 1e-14
            assert c["H12"] <= c["summed"] * (1 + 1e-12)


def test_burgers_snapshots_shape_and_finite():
    from certsvd import burgers_snapshots
    S = burgers_snapshots(nx=100, nsnap=50)
    assert S.shape == (100, 50) and np.all(np.isfinite(S))


# ---------------------------------------------------- validated (double precision)
def test_validated_fixed_rank_encloses_true_error():
    from certsvd import ValidatedSVD
    st = LJBlockStream(60, 50, seed=9, gap_ratio=1.0)
    vs = ValidatedSVD(st.A.copy(), rank=8, ell=16)
    for _ in range(300):
        L, M, eta = st.next_with_error()
        vs.update(L, M, eta=eta)
        eps = fro(st.A - vs.approx()); c = vs.certificates()
        assert c["lower"] <= eps <= c["H"] <= c["B"]


def test_validated_defect_bound_dominates_true_defect():
    from certsvd import validated_block_update
    rng = np.random.default_rng(10)
    U, _ = np.linalg.qr(rng.standard_normal((40, 5))); V, _ = np.linalg.qr(rng.standard_normal((30, 5)))
    S = np.array([5.0, 3.0, 2.0, 1.0, 0.5])
    L, M = rng.standard_normal((40, 2)), rng.standard_normal((30, 2))
    Un, Sig, Vn, om = validated_block_update(U, S, V, L, M)
    true = fro((U * S) @ V.T + L @ M.T - (Un * Sig) @ Vn.T)   # computed, itself ~u-accurate
    assert om >= true and om < 1e-12 * fro(S)


def test_validated_adaptive_tolerance():
    from certsvd import ValidatedSVD
    st = LJBlockStream(40, 30, seed=11, gap_ratio=1.0)
    tau = 2e-3
    vs = ValidatedSVD(st.A.copy(), tol=tau, ell=16, rmax=20)
    for _ in range(300):
        L, M, eta = st.next_with_error()
        vs.update(L, M, eta=eta, exact=lambda: st.A.copy())
        assert fro(st.A - vs.approx()) <= tau * fro(st.A)


def test_orth_defect_bound_frobenius_not_spectral():
    """theta_X must use Frobenius norms: for a Hadamard-type X, || |X|^T|X| ||_2 = q >> ||X||_2^2 = 1."""
    from certsvd.validated import orth_defect_up
    q = 32
    H = np.array([[1.0]])
    while H.shape[0] < q:
        H = np.block([[H, H], [H, -H]])
    X = H / np.sqrt(q)
    assert np.isclose(np.linalg.norm(np.abs(X).T @ np.abs(X), 2), q)
    rng = np.random.default_rng(12)
    Xp = X + 1e-9 * rng.standard_normal(X.shape)
    true = np.linalg.norm(Xp.T @ Xp - np.eye(q), 2)          # ~1e-9, far above rounding
    assert orth_defect_up(Xp) >= true


def test_fro_enclose_against_exact():
    """Validated ||A||_F encloses the exact value (computed with Python's exact rationals),
    including entries whose squares underflow."""
    from fractions import Fraction
    from certsvd.validated import fro_enclose
    rng = np.random.default_rng(13)
    cases = [rng.standard_normal((50, 7)), 1e-170 * rng.standard_normal((20, 3)),
             np.array([[1e-320, 3e-321]]), rng.standard_normal(1000) * 10.0 ** rng.integers(-30, 30, 1000)]
    for A in cases:
        lo, hi = fro_enclose(A)
        s = sum(Fraction(float(x)) ** 2 for x in np.ravel(A))      # exact sum of squares
        assert Fraction(lo) ** 2 <= s <= Fraction(hi) ** 2


def test_directed_rounding_helpers():
    from fractions import Fraction
    from certsvd.validated import add_up, mul_up, mul_dn, gam_up
    a, b, c = 0.1, 0.2, 0.3
    assert Fraction(add_up(a, b, c)) >= Fraction(a) + Fraction(b) + Fraction(c)
    assert Fraction(mul_up(a, b, c)) >= Fraction(a) * Fraction(b) * Fraction(c)
    assert Fraction(mul_dn(a, b, c)) <= Fraction(a) * Fraction(b) * Fraction(c)
    n = 37; u = Fraction(1, 2 ** 53)
    assert Fraction(gam_up(n)) >= n * u / (1 - n * u)


def test_validated_rectangular_core_uses_both_inner_dimensions():
    """The left and right factor products can have different inner dimensions."""
    from certsvd.validated import validated_block_update

    rng = np.random.default_rng(314)
    m, n, k = 12, 13, 3
    U, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V, _ = np.linalg.qr(rng.standard_normal((n, k)))
    S = np.array([4.0, 2.0, 1.0])

    # L lies entirely in span(U): left core dimension k.
    # Use p=3 columns, matching M's three update columns.
    L = U @ rng.standard_normal((k, 3))

    # M has three independent directions orthogonal to span(V):
    # right core dimension k+3, making the core rectangular.
    Q, _ = np.linalg.qr(np.column_stack(
        [V, rng.standard_normal((n, 3))]
    ))
    Qextra = Q[:, k:k+3]
    M = Qextra @ rng.standard_normal((3, 3))

    Un, Sig, Vn, omega = validated_block_update(U, S, V, L, M)
    assert Un.shape[1] == k
    assert Vn.shape[1] == k
    assert omega >= fro((U * S) @ V.T + L @ M.T - (Un * Sig) @ Vn.T)

    # Reverse the asymmetry: right update lies in span(V), left has extra directions.
    M2 = V @ rng.standard_normal((k, 3))
    Q2, _ = np.linalg.qr(np.column_stack(
        [U, rng.standard_normal((m, 2))]
    ))
    L2 = Q2[:, k:k+2] @ rng.standard_normal((2, 3))
    Un2, Sig2, Vn2, omega2 = validated_block_update(U, S, V, L2, M2)
    assert Un2.shape[1] == k
    assert Vn2.shape[1] == k
    assert omega2 >= fro((U * S) @ V.T + L2 @ M2.T - (Un2 * Sig2) @ Vn2.T)


def test_validated_adaptive_rank_search_checks_all_larger_candidates():
    """A preliminary rank estimate must not cap certification at three ranks."""
    from certsvd import ValidatedSVD
    A0 = np.diag([10.0, 1.0, 0.8, 0.6, 0.4, 0.2])
    vs = ValidatedSVD(A0, tol=0.5, ell=0, rmax=6)
    Sig = np.array([10.0, 1.0, 0.8, 0.6, 0.4, 0.2])
    # The first estimate is rank 1; all ranks through rmax must be tried.
    assert vs._candidates(Sig, 0.0) == [1, 2, 3, 4, 5, 6]


def test_input_error_bound_is_rigorous_under_cancellation():
    """gamma_1 ||fl(new - old)|| bounds the exact rounding error of the subtraction,
    checked with exact rational arithmetic, including nearly equal operands."""
    from fractions import Fraction
    from certsvd.validated import input_error_bound
    rng = np.random.default_rng(15)
    old = rng.standard_normal(4000) * 10.0 ** rng.integers(-20, 20, 4000)
    rel = np.where(rng.random(4000) < 0.5, 10.0 ** rng.integers(-16, -1, 4000), 1.0)
    new = old * (1 + rel * rng.standard_normal(4000))
    d = new - old
    err2 = sum((Fraction(float(di)) - (Fraction(float(n)) - Fraction(float(o)))) ** 2
               for di, n, o in zip(d, new, old))
    eta = input_error_bound(old, new)
    assert err2 > 0                                   # some subtractions are inexact
    assert Fraction(eta) ** 2 >= err2


def test_next_with_error_covers_row_and_column_moves():
    """The stream bound uses the difference vector for both row and column moves
    (not the unit vector e_j), and scales with it."""
    from certsvd.validated import gam_up, fro_up
    st = LJBlockStream(30, 25, seed=16, gap_ratio=1.0)
    seen = set()
    for _ in range(200):
        L, M, eta = st.next_with_error()
        col = np.count_nonzero(M) == 1 and M.shape[0] == st.n
        d = L if col else M
        seen.add(col)
        assert eta >= gam_up(1) * np.linalg.norm(d) * (1 - 1e-12)
        assert eta <= 2 * gam_up(1) * fro_up(d)       # proportional to ||d||, not to 1
    assert seen == {True, False}


def test_subnormal_differences_are_exact_and_overflow_is_refused():
    """With gradual underflow, a subnormal difference of two doubles is exact,
    so gamma_1 ||fl(new - old)|| remains a valid bound there too."""
    from fractions import Fraction
    from certsvd.validated import input_error_bound, check_gradual_underflow
    check_gradual_underflow()
    rng = np.random.default_rng(22)
    tiny = 2.0 ** -1022
    old = rng.uniform(-4, 4, 5000) * tiny
    new = rng.uniform(-4, 4, 5000) * tiny
    d = new - old
    sub = np.abs(d) < tiny
    assert sub.sum() > 500
    assert all(Fraction(float(di)) == Fraction(float(n)) - Fraction(float(o))
               for di, n, o in zip(d[sub], new[sub], old[sub]))
    assert input_error_bound(old, new) >= 0.0
    with np.errstate(over="ignore"):
        with pytest.raises(FloatingPointError):
            input_error_bound(np.array([-1.7e308]), np.array([1.7e308]))
