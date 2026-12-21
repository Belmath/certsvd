"""Test problems: LJ far-field blocks with moving atoms, and a synthetic entry-update stream."""
from __future__ import annotations

import numpy as np

__all__ = ["lj", "coulomb", "lj_block", "LJBlockStream", "entry_update_stream", "burgers_snapshots"]


def lj(r, eps=1.0, sigma=1.0):
    sr6 = (sigma / r) ** 6
    return 4.0 * eps * (sr6 * sr6 - sr6)


def coulomb(r):
    return 1.0 / r


KERNELS = {"lj": lj, "coulomb": coulomb}


def lj_block(X, Y, kernel="lj"):
    D = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2))
    return KERNELS[kernel](D)


class LJBlockStream:
    """Two cubic cells of m and n atoms at reduced density `density`, separated by a
    gap of `gap_ratio` cell widths along x. Each step moves one random atom (in
    either cell) by a Gaussian displacement with standard deviation `step`, giving
    an exact row or column update of the scalar-potential block."""

    def __init__(self, m, n, seed, density=0.8, gap_ratio=0.5, step=0.05, kernel="lj"):
        self.rng = np.random.default_rng(seed)
        self.kernel = kernel
        self.m, self.n, self.step = m, n, step
        side_x = (m / density) ** (1 / 3)
        side_y = (n / density) ** (1 / 3)
        self.X = side_x * self.rng.random((m, 3))
        self.Y = side_y * self.rng.random((n, 3))
        self.Y[:, 0] += side_x * (1 + gap_ratio)
        self.A = lj_block(self.X, self.Y, kernel)

    def next(self):
        if self.rng.random() < self.m / (self.m + self.n):
            i = self.rng.integers(self.m)
            self.X[i] += self.step * self.rng.standard_normal(3)
            new = lj_block(self.X[i:i + 1], self.Y, self.kernel)[0]
            old = self.A[i].copy()
            d = new - old
            self.last_old, self.last_new = old, new.copy()
            self.A[i] = new
            L = np.zeros((self.m, 1)); L[i, 0] = 1.0
            return L, d[:, None]
        j = self.rng.integers(self.n)
        self.Y[j] += self.step * self.rng.standard_normal(3)
        new = lj_block(self.X, self.Y[j:j + 1], self.kernel)[:, 0]
        old = self.A[:, j].copy()
        c = new - old
        self.last_old, self.last_new = old, new.copy()
        self.A[:, j] = new
        R = np.zeros((self.n, 1)); R[j, 0] = 1.0
        return c[:, None], R

    def next_with_error(self):
        """Return (L, M, eta), including a bound for rounding in new-old."""
        from .validated import input_error_bound
        L, M = self.next()
        eta = input_error_bound(self.last_old, self.last_new)
        return L, M, eta


def entry_update_stream(seed, m=50, n=40, true_rank=5, noise=1e-2, size=0.1):
    """Synthetic stream in the style of Staykov (2026): rank-5 matrix plus noise,
    followed by random single-entry updates A_ij += size * N(0,1)."""
    rng = np.random.default_rng(seed)
    A0 = rng.standard_normal((m, true_rank)) @ rng.standard_normal((true_rank, n))
    A0 += noise * rng.standard_normal((m, n))

    def updates():
        while True:
            i, j = rng.integers(m), rng.integers(n)
            L = np.zeros((m, 1)); L[i, 0] = size * rng.standard_normal()
            R = np.zeros((n, 1)); R[j, 0] = 1.0
            yield L, R

    return A0, updates()


def burgers_snapshots(nx=400, nsnap=800, nu=0.01, t_end=1.0, every=None):
    """Snapshots of viscous Burgers u_t + u u_x = nu u_xx on [0,1), periodic,
    u0 = sin(2 pi x) + 0.5; explicit upwind/central scheme. Returns nx x nsnap array."""
    x = np.arange(nx) / nx
    dx = 1.0 / nx
    dt = 0.2 * min(dx * dx / nu, dx / 2.0)
    nsteps = int(np.ceil(t_end / dt))
    every = every or max(1, nsteps // nsnap)
    u = np.sin(2 * np.pi * x) + 0.5
    snaps = []
    for s in range(nsteps):
        up, um = np.roll(u, -1), np.roll(u, 1)
        adv = np.where(u > 0, u * (u - um) / dx, u * (up - u) / dx)
        u = u + dt * (nu * (up - 2 * u + um) / dx ** 2 - adv)
        if s % every == 0:
            snaps.append(u.copy())
        if len(snaps) == nsnap:
            break
    return np.array(snaps).T
