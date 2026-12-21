"""Certified incremental truncated SVD.

Maintains Ahat_t = U diag(S) V^T under exact low-rank updates A_t = A_{t-1} + L R^T
and three error certificates for eps_t = ||A_t - Ahat_t||_F:

* summed-tail bound      B_t = B_{t-1} + delta_t + omega_t          (Theorem 5.2)
* tracked certificate    T_t = ||Rtil_t||_F + zeta_t                (Theorem 6.1)
* hybrid certificate     H_t = min(H_{t-1} + delta_t + omega_t, T_t) (Theorem 6.1(iii))

omega_t is the measured step defect ||Ahat_{t-1} + L R^T - Ahat_t - D_t||_F,
which carries rounding and rank-filter errors into every certificate
(Proposition 6.9 of the draft). One tracker is kept per tracking rank ell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import block_update, factored_norm, recompress

__all__ = ["CertifiedSVD", "StepInfo"]


@dataclass
class _Tracker:
    ell: int
    X: np.ndarray
    Y: np.ndarray
    zeta: float
    H: float
    kept: float = 0.0

    @property
    def T(self) -> float:
        return self.kept + self.zeta

    @property
    def lower(self) -> float:
        return max(self.kept - self.zeta, 0.0)


@dataclass
class StepInfo:
    rank: int
    delta: float
    omega: float
    refreshed: bool = False
    certified_ok: bool = True


@dataclass
class CertifiedSVD:
    """Incremental SVD with certificates.

    Parameters
    ----------
    A0 : initial matrix (dense, used once).
    rank : fixed retained rank, or None for adaptive rank under tolerance `tol`.
    tol : relative Frobenius tolerance for adaptive rank selection.
    ells : tracking ranks for which tracked/hybrid certificates are kept.
    select_with : 'summed' or an ell in `ells`; certificate used for rank selection.
    rmax : maximum retained rank in adaptive mode.
    """

    A0: np.ndarray
    rank: int | None = None
    tol: float | None = None
    ells: tuple = ()
    select_with: object = "summed"
    rmax: int = 50
    reorth: bool = True
    trackers: dict = field(default_factory=dict, init=False)
    refreshes: int = field(default=0, init=False)
    omega_sum: float = field(default=0.0, init=False)

    def __post_init__(self):
        if (self.rank is None) == (self.tol is None):
            raise ValueError("give exactly one of rank, tol")
        self._init_from_exact(self.A0)
        del self.A0

    # ------------------------------------------------------------------ setup
    def _init_from_exact(self, A):
        Uf, sf, Vft = np.linalg.svd(A, full_matrices=False)
        k = self.rank if self.rank is not None else self._fresh_rank(sf)
        self.U, self.S, self.V = Uf[:, :k], sf[:k].copy(), Vft[:k].T
        tail = float(np.sqrt(np.sum(sf[k:] ** 2)))
        self.B = tail
        for ell in self.ells:
            X, Y = Uf[:, k:k + ell] * sf[k:k + ell], Vft[k:k + ell].T
            zeta = float(np.sqrt(np.sum(sf[k + ell:] ** 2)))
            kept = float(np.sqrt(np.sum(sf[k:k + ell] ** 2)))
            self.trackers[ell] = _Tracker(ell, X, Y, zeta, tail, kept)

    def _cap(self):
        return self.tol / (1.0 + self.tol)

    def _fresh_rank(self, s):
        cap = self._cap()
        for r in range(1, min(self.rmax, s.size) + 1):
            if np.sqrt(np.sum(s[r:] ** 2)) <= cap * np.linalg.norm(s[:r]):
                return r
        return min(self.rmax, s.size)

    def budget(self) -> float:
        """Current certified error bound used for rank selection."""
        if self.select_with == "summed":
            return self.B
        return self.trackers[self.select_with].H

    # ----------------------------------------------------------------- update
    def update(self, L, R, exact=None, E_fac=None, eta=0.0) -> StepInfo:
        """Apply A <- A + L R^T + E, where L R^T is the (possibly compressed) update
        that is applied to the factorization and E is the compression error.

        E_fac=(Xe, Ye): E = Xe Ye^T is known in factored form (e.g. SVD tail of the
            exact update); it is tracked exactly (hat-eta = 0).
        eta: otherwise, a computable bound on ||E||_F, added to every certificate.
        `exact()` returns the current exact matrix and is called only if the
        adaptive rule needs a refresh (recompression)."""
        U0, S0, V0 = self.U, self.S, self.V
        if E_fac is not None:
            eta = factored_norm([E_fac[0]], [E_fac[1]])
        if self.rank is not None:
            rule = lambda s: min(self.rank, s.size)
        else:
            b0, cap = self.budget() + eta, self._cap()

            def rule(s):
                for r in range(1, min(self.rmax, s.size) + 1):
                    if b0 + np.sqrt(np.sum(s[r:] ** 2)) <= cap * np.linalg.norm(s[:r]):
                        return r
                return -1

        (U1, S1, V1), (P, lam, Q) = block_update(
            U0, S0, V0, L, R, lambda s: max(rule(s), 0) or min(self.rmax, s.size),
            reorth=self.reorth)
        if self.rank is None and rule(np.concatenate([S1, lam])) < 0:
            if exact is None:
                raise RuntimeError("tolerance cannot be certified and no exact() given")
            self.refreshes += 1
            self.trackers.clear()
            self._init_from_exact(exact())
            return StepInfo(self.S.size, 0.0, 0.0, refreshed=True)

        PL = P * lam
        omega = factored_norm([U0 * S0, L, -(U1 * S1), -PL], [V0, R, V1, Q])
        delta = factored_norm([PL], [Q])
        self.U, self.S, self.V = U1, S1, V1
        self.B += eta + delta + omega
        self.omega_sum += omega
        for tr in self.trackers.values():
            Xs, Ys = [tr.X, PL], [tr.Y, Q]
            eta_hat = eta
            if E_fac is not None:
                Xs.append(E_fac[0]); Ys.append(E_fac[1]); eta_hat = 0.0
            X, Y, xi, kept = recompress(np.hstack(Xs), np.hstack(Ys), tr.ell)
            tr.X, tr.Y, tr.kept = X, Y, kept
            tr.zeta += eta_hat + xi + omega
            tr.H = min(tr.H + eta + delta + omega, tr.T)
        ok = True
        if self.tol is not None:
            ok = self.budget() <= self._cap() * float(np.linalg.norm(self.S)) * (1 + 1e-12)
        return StepInfo(self.S.size, delta, omega, certified_ok=ok)

    # ---------------------------------------------------------------- queries
    def approx(self) -> np.ndarray:
        return (self.U * self.S) @ self.V.T

    def certificates(self) -> dict:
        out = {"summed": self.B}
        for ell, tr in self.trackers.items():
            out[f"T{ell}"], out[f"H{ell}"], out[f"low{ell}"] = tr.T, tr.H, tr.lower
        return out
