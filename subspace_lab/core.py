"""Toy simulation of online subspace tracking for Kronecker preconditioners.

Mechanisms under test (arXiv:2612.27616): SOAP keeps Adam moments in the
rotated eigenbasis of the Kronecker factors, so every basis refresh must
transport the moments; coupled KL-Shampoo keeps moments in parameter
coordinates and uses the basis only to build whiteners, so a low-rank
identity-plus-low-rank whitener still acts on every direction and no
moments move when the basis changes.  Partial (panel) refresh updates only
the leading eigenspace.

Model: matrix quadratic  f(W) = 1/2 tr((W-W*)^T A (W-W*) B)  with
Kronecker Hessian A (x) B, plus gradient noise whose row covariance has a
slowly rotating eigenbasis (the drift the tracker must follow).  Factors
L = EMA[G G^T], R = EMA[G^T G] are estimated online exactly as in
Shampoo/SOAP.  All optimizers share the same gradient stream per seed.
"""
from __future__ import annotations

import numpy as np


def _orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return q


class Problem:
    """Kronecker quadratic with rotating gradient-noise covariance."""

    def __init__(self, m: int = 24, n: int = 24, cond_a: float = 31.0,
                 cond_b: float = 10.0, noise_spread: float = 2.0,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.m, self.n = m, n
        self.QA, self.QB = _orth(m, rng), _orth(n, rng)
        self.a = np.logspace(0, np.log10(cond_a), m)
        self.b = np.logspace(0, np.log10(cond_b), n)
        self.A = (self.QA * self.a) @ self.QA.T
        self.B = (self.QB * self.b) @ self.QB.T
        self.Wstar = rng.standard_normal((m, n)) * 0.5
        self.noise_lam = np.logspace(noise_spread, 0, m)
        self._noise_cache: dict = {}

    def loss(self, W: np.ndarray) -> float:
        D = W - self.Wstar
        return 0.5 * float(np.trace(D.T @ self.A @ D @ self.B))

    def noise_sqrt(self, t: int, omega: float, drift_where: str = "all") -> np.ndarray:
        """Square root of the row noise covariance at step t.

        The eigenbasis rotates by omega*t inside adjacent eigen-planes.
        drift_where restricts rotation to the leading ('top') or trailing
        ('tail') half of the spectrum.
        """
        key = (t, omega, drift_where)
        if key in self._noise_cache:
            return self._noise_cache[key]
        m = self.m
        th = omega * t
        R = np.eye(m)
        c, s = np.cos(th), np.sin(th)
        for i in range(0, m - 1, 2):
            if drift_where == "top" and i >= m // 2:
                continue
            if drift_where == "tail" and i < m // 2:
                continue
            R[i, i] = c; R[i + 1, i + 1] = c
            R[i, i + 1] = -s; R[i + 1, i] = s
        QL = self.QA @ R
        out = (QL * np.sqrt(self.noise_lam)) @ QL.T
        self._noise_cache[key] = out
        return out

    def true_leading(self, t: int, omega: float, k: int,
                     drift_where: str = "all") -> np.ndarray:
        """True leading-k eigenspace of the noise covariance at step t."""
        S = self.noise_sqrt(t, omega, drift_where)
        w, V = np.linalg.eigh(S @ S.T)
        return V[:, np.argsort(w)[::-1][:k]]


def subspace_angle(U: np.ndarray, V: np.ndarray) -> float:
    """Largest principal angle (radians) between span(U) and span(V)."""
    sv = np.linalg.svd(U.T @ V, compute_uv=False)
    return float(np.arccos(np.clip(sv.min(), -1.0, 1.0)))


def sorted_eigh(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, V = np.linalg.eigh(M)
    idx = np.argsort(w)[::-1]
    return w[idx], V[:, idx]


def panel_refresh(L: np.ndarray, Q_old: np.ndarray, panel: int) -> np.ndarray:
    """Refresh only the leading `panel` eigenvectors of L.

    The remaining basis vectors are the old ones re-orthogonalised against
    the fresh panel (Procrustes-style reuse), so the complement is stale
    by construction.  panel == d is a full refresh.
    """
    d = L.shape[0]
    if panel >= d:
        return sorted_eigh(L)[1]
    _, V = sorted_eigh(L)
    top = V[:, :panel]
    rest = Q_old - top @ (top.T @ Q_old)
    Qr, _ = np.linalg.qr(rest)
    return np.hstack([top, Qr[:, :d - panel]])


def whitener(L: np.ndarray, rank: int | None = None,
             mode: str = "identity_plus") -> np.ndarray:
    """L^{-1/4} whitener, eigenvalue-normalised to geometric mean 1.

    mode='identity_plus': rank-r approximation I + U diag(s_r - 1) U^T,
    which acts as identity on the complement.  mode='truncated':
    U diag(s_r) U^T, which annihilates the complement.  rank=None or
    rank>=d gives the dense whitener in both modes.
    """
    d = L.shape[0]
    w, V = sorted_eigh(L)
    s = (np.maximum(w, 1e-12)) ** (-0.25)
    s = s / np.exp(np.mean(np.log(s)))
    if rank is None or rank >= d:
        return (V * s) @ V.T
    U = V[:, :rank]
    if mode == "identity_plus":
        return np.eye(d) + (U * (s[:rank] - 1.0)) @ U.T
    if mode == "truncated":
        return (U * s[:rank]) @ U.T
    raise ValueError(mode)


def transport_moments(mm: np.ndarray, vv: np.ndarray,
                      QL_old: np.ndarray, QR_old: np.ndarray,
                      QL_new: np.ndarray, QR_new: np.ndarray):
    """Transport Adam moments across a SOAP basis change.

    First moment rotates exactly.  The diagonal second moment transforms
    as (R^2)^T v (S^2) elementwise, which is exact only if the old-basis
    gradient components are independent; otherwise it discards the
    cross-component covariance the diagonal cannot represent.
    """
    Rm = QL_old.T @ QL_new
    Rn = QR_old.T @ QR_new
    return Rm.T @ mm @ Rn, (Rm ** 2).T @ vv @ (Rn ** 2)


def run_optimizer(prob: Problem, kind: str, steps: int = 300, lr: float = 0.01,
                  omega: float = 0.002, refresh: int = 50, rank: int = 6,
                  panel: int = 6, beta2: float = 0.95, seed: int = 1,
                  noise: float = 0.05, drift_where: str = "all",
                  one_sided: bool = False) -> dict:
    """Run one optimizer; returns tail-mean loss and the loss curve.

    kind: adam | soap | soap_notransport | soap_panel | soap_lr |
          coupled | coupled_lr | coupled_trunc
    soap_lr refreshes only the leading `rank` basis vectors (complement
    frozen/stale) while moments live in that mixed basis.
    coupled* whitens the gradient and keeps Adam moments in parameter
    coordinates, so basis changes never touch the moments.
    """
    rng = np.random.default_rng(seed)
    m, n = prob.m, prob.n
    W = np.zeros((m, n))
    L = np.eye(m) * 1e-3
    Rr = np.eye(n) * 1e-3
    QL, QR = np.eye(m), np.eye(n)
    WL = WR = None  # cached coupled whiteners, rebuilt on refresh
    mm = np.zeros((m, n)); vv = np.zeros((m, n))
    b1 = 0.9
    losses = []
    for t in range(1, steps + 1):
        losses.append(prob.loss(W))
        SL = prob.noise_sqrt(t, omega, drift_where)
        Z = rng.standard_normal((m, n))
        D = W - prob.Wstar
        G = prob.A @ D @ prob.B + noise * (SL @ Z) / np.sqrt(n)
        L = beta2 * L + (1 - beta2) * (G @ G.T) / n
        Rr = beta2 * Rr + (1 - beta2) * (G.T @ G) / m

        if kind.startswith("soap") and (t == 1 or (refresh and t % refresh == 1)):
            if kind == "soap_panel":
                QL_new = panel_refresh(L, QL, panel)
            elif kind == "soap_lr":
                QL_new = panel_refresh(L, QL, rank)
            else:
                QL_new = sorted_eigh(L)[1]
            QR_new = np.eye(n) if one_sided else sorted_eigh(Rr)[1]
            if kind != "soap_notransport" and t > 1:
                mm, vv = transport_moments(mm, vv, QL, QR, QL_new, QR_new)
            QL, QR = QL_new, QR_new

        def adam(Gin: np.ndarray) -> np.ndarray:
            nonlocal mm, vv
            mm = b1 * mm + (1 - b1) * Gin
            vv = beta2 * vv + (1 - beta2) * Gin ** 2
            return (mm / (1 - b1 ** t)) / (np.sqrt(vv / (1 - beta2 ** t)) + 1e-8)

        if kind == "adam":
            upd = adam(G)
        elif kind.startswith("soap"):
            upd = QL @ adam(QL.T @ G @ QR) @ QR.T
        elif kind.startswith("coupled"):
            if WL is None or (refresh and t % refresh == 1):
                r = rank if kind in ("coupled_lr", "coupled_trunc") else None
                mode = "truncated" if kind == "coupled_trunc" else "identity_plus"
                WL = whitener(L, r, mode)
                WR = np.eye(n) if one_sided else whitener(Rr, r, mode)
            upd = adam(WL @ G @ WR)
        else:
            raise ValueError(kind)
        W = W - lr * upd
    losses = np.array(losses)
    return {"tail": float(np.mean(losses[-50:])), "losses": losses}


def best_lr(prob: Problem, kind: str, lrs=(0.002, 0.005, 0.01, 0.02, 0.04),
            seeds=(1, 2, 3), **kw) -> tuple[float, float]:
    """Tune lr per method on the same seeds; return (tail loss, lr)."""
    best = (np.inf, lrs[0])
    for lr in lrs:
        val = float(np.mean([run_optimizer(prob, kind, lr=lr, seed=s, **kw)["tail"]
                             for s in seeds]))
        if val < best[0]:
            best = (val, lr)
    return best


def state_bytes_per_param(d: int, rank: int, kind: str) -> float:
    """Optimizer-state bytes per parameter for a square d x d layer.

    Explicit accounting assumptions (stated, not the paper's):
    adam_fp32: m+v fp32 = 8.  adam_bf16: 4.
    soap_two: m+v fp32 + two fp32 bases (2 d^2) = 8 + 8.
    soap_one: m+v fp32 + one fp32 basis = 8 + 4.
    coupled_lr: m+v bf16 (4) + two rank-r whitener bases fp32 (8r/d).
    spikeflat_lr: m bf16 (2) + factored v bf16 both axes (4r/d)
                  + two rank-r whitener bases fp32 (8r/d); no d^2 buffer.
    """
    if kind == "adam_fp32":
        return 8.0
    if kind == "adam_bf16":
        return 4.0
    if kind == "soap_two":
        return 16.0
    if kind == "soap_one":
        return 12.0
    if kind == "coupled_lr":
        return 4.0 + 8.0 * rank / d
    if kind == "spikeflat_lr":
        return 2.0 + 12.0 * rank / d
    raise ValueError(kind)


def refresh_flops(d: int, panel: int | None = None, iters: int = 3) -> float:
    """Modelled refresh cost for both Kronecker factors of a d x d layer.

    Full symmetric eigendecomposition modelled as 9 d^3 per factor.
    Panel refresh by warm-started subspace iteration: `iters` rounds of
    d^2 * panel matmul + QR d * panel^2, per factor.
    """
    if panel is None or panel >= d:
        return 2 * 9.0 * d ** 3
    return 2 * iters * (d ** 2 * panel + d * panel ** 2)
