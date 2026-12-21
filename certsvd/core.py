"""Low-level linear algebra: block SVD update, recompression, factored norms."""
from __future__ import annotations

import numpy as np

__all__ = ["orth_complement", "block_update", "recompress", "factored_norm"]


def orth_complement(B: np.ndarray, W: np.ndarray, tol: float, reorth: bool = True):
    """Split W = B P + Q C with Q orthonormal and orthogonal to range(B).

    Uses one reorthogonalisation pass and an SVD-based rank filter: directions
    of the residual with singular value <= tol are dropped (their contribution
    is then absent from the update and shows up in the step defect).
    """
    P = B.T @ W
    Wp = W - B @ P
    if reorth:
        corr = B.T @ Wp
        Wp -= B @ corr
        P += corr
    if Wp.shape[1] == 0:
        return P, np.zeros((B.shape[0], 0)), np.zeros((0, 0))
    Uw, sw, _ = np.linalg.svd(Wp, full_matrices=False)
    Q = Uw[:, sw > tol]
    return P, Q, Q.T @ Wp


def block_update(U, S, V, L, R, rank_rule, tol_rel: float = 1e-13, reorth: bool = True):
    """Exact SVD of U diag(S) V^T + L R^T from a small core, then truncation.

    rank_rule(sigma) -> number of singular values to keep.
    Returns (U1, S1, V1), (P, lam, Q): kept factors and discarded factors, so that
    U diag(S) V^T + L R^T = U1 diag(S1) V1^T + P diag(lam) Q^T up to rounding.
    """
    scale = max(np.linalg.norm(L), np.linalg.norm(R), S[0] if S.size else 0.0, 1e-300)
    tol = tol_rel * scale
    P, QL, CL = orth_complement(U, L, tol, reorth)
    Qc, QR, CR = orth_complement(V, R, tol, reorth)
    k = S.size
    Ua, Va = np.hstack([U, QL]), np.hstack([V, QR])
    K = np.zeros((Ua.shape[1], Va.shape[1]))
    K[:k, :k] = np.diag(S)
    K += np.vstack([P, CL]) @ np.vstack([Qc, CR]).T
    Uk, Sk, Vkt = np.linalg.svd(K, full_matrices=False)
    r = int(rank_rule(Sk))
    Un, Vn = Ua @ Uk, Va @ Vkt.T
    return (Un[:, :r], Sk[:r], Vn[:, :r]), (Un[:, r:], Sk[r:], Vn[:, r:])


def recompress(X, Y, ell: int):
    """Best rank-ell approximation of X Y^T.

    Returns (X2, Y2, xi, kept_norm): X2 Y2^T = T_ell(X Y^T), xi = ||X Y^T - X2 Y2^T||_F,
    kept_norm = ||X2 Y2^T||_F.
    """
    if X.shape[1] == 0:
        return X, Y, 0.0, 0.0
    Qx, Rx = np.linalg.qr(X)
    Qy, Ry = np.linalg.qr(Y)
    W, s, Zt = np.linalg.svd(Rx @ Ry.T)
    ell = min(ell, s.size)
    xi = float(np.sqrt(np.sum(s[ell:] ** 2)))
    kept = float(np.sqrt(np.sum(s[:ell] ** 2)))
    return Qx @ (W[:, :ell] * s[:ell]), Qy @ Zt[:ell].T, xi, kept


def factored_norm(Xs, Ys) -> float:
    """||sum_i Xs[i] Ys[i]^T||_F without forming the m x n matrix."""
    X, Y = np.hstack(Xs), np.hstack(Ys)
    if X.shape[1] == 0:
        return 0.0
    return float(np.linalg.norm(np.linalg.qr(X)[1] @ np.linalg.qr(Y)[1].T))
