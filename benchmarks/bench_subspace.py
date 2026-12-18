"""Benchmark tables for subspace-tracking-lab. Run: python3 benchmarks/bench_subspace.py"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from subspace_lab.core import (Problem, best_lr, panel_refresh, refresh_flops,
                               run_optimizer, sorted_eigh, state_bytes_per_param,
                               subspace_angle, transport_moments, whitener)

t0 = time.time()
prob = Problem()
print(f"init loss {prob.loss(np.zeros((prob.m, prob.n))):.3f}")

print("\n[1] End-to-end race, lr tuned per method, 3 seeds, tail-mean loss")
for noise in (0.0, 0.05, 0.2):
    row = []
    for kind, kw in [("adam", {}), ("soap", {}), ("soap", {"one_sided": True}),
                     ("coupled", {}), ("coupled", {"one_sided": True}),
                     ("coupled_lr", {})]:
        val, lr = best_lr(prob, kind, noise=noise, **kw)
        label = kind + ("-1side" if kw.get("one_sided") else "")
        row.append(f"{label}={val:.4f}@{lr}")
    print(f" noise={noise}: " + "  ".join(row))

print("\n[2] Drift rate omega (noise=0.05, refresh=50, tuned lr)")
for omega in (0.0, 0.002, 0.01, 0.03):
    row = []
    for kind, kw in [("adam", {}), ("soap", {"one_sided": True}),
                     ("soap", {"one_sided": True, "refresh": 0}),
                     ("coupled", {}), ("coupled_lr", {})]:
        val, _ = best_lr(prob, kind, noise=0.05, omega=omega, **kw)
        label = kind + ("-stale" if kw.get("refresh") == 0 else "")
        row.append(f"{label}={val:.4f}")
    print(f" omega={omega}: " + "  ".join(row))

print("\n[3] Refresh period at omega=0.01 (soap one-sided vs coupled)")
for refresh in (5, 20, 50, 150, 0):
    s, _ = best_lr(prob, "soap", noise=0.05, omega=0.01, refresh=refresh,
                   one_sided=True)
    c, _ = best_lr(prob, "coupled", noise=0.05, omega=0.01, refresh=refresh)
    print(f" refresh={refresh or 'never'}: soap-1side={s:.4f} coupled={c:.4f}")

print("\n[4] Panel refresh size, drift in top half vs tail half (omega=0.01)")
for where in ("top", "tail"):
    row = []
    for panel in (2, 6, 12, 24):
        val, _ = best_lr(prob, "soap_panel", noise=0.05, omega=0.01,
                         panel=panel, drift_where=where, one_sided=True)
        row.append(f"panel{panel}={val:.4f}")
    print(f" drift={where}: " + "  ".join(row))

print("\n[5] Moment transport ablation (soap one-sided, omega=0.01)")
for refresh in (5, 20, 50):
    a, _ = best_lr(prob, "soap", noise=0.05, omega=0.01, refresh=refresh,
                   one_sided=True)
    b, _ = best_lr(prob, "soap_notransport", noise=0.05, omega=0.01,
                   refresh=refresh, one_sided=True)
    print(f" refresh={refresh}: transport={a:.4f} no-transport={b:.4f} "
          f"ratio={b / a:.2f}x")

print("\n[6] Rank sweep: coupled identity-plus vs truncated vs soap_lr (omega=0.01)")
for rank in (2, 4, 6, 12, 24):
    a, _ = best_lr(prob, "coupled_lr", noise=0.05, omega=0.01, rank=rank)
    b, _ = best_lr(prob, "coupled_trunc", noise=0.05, omega=0.01, rank=rank)
    c, _ = best_lr(prob, "soap_lr", noise=0.05, omega=0.01, rank=rank,
                   one_sided=True)
    print(f" rank={rank}: coupled-lr={a:.4f} coupled-trunc={b:.4f} soap-lr={c:.4f}")

print("\n[7] One-sided vs two-sided as column anisotropy cond_b grows (noise=0.05)")
for cond_b in (1.0, 10.0, 100.0, 1000.0):
    p = Problem(cond_b=cond_b)
    s1, _ = best_lr(p, "soap", noise=0.05, one_sided=True)
    s2, _ = best_lr(p, "soap", noise=0.05)
    c1, _ = best_lr(p, "coupled", noise=0.05, one_sided=True)
    c2, _ = best_lr(p, "coupled", noise=0.05)
    print(f" cond_b={cond_b:g}: soap 1side={s1:.4f} 2side={s2:.4f} | "
          f"coupled 1side={c1:.4f} 2side={c2:.4f}")

print("\n[8] Factor EMA beta2 at omega=0.01 (lag vs estimation noise)")
for beta2 in (0.8, 0.9, 0.95, 0.99, 0.999):
    s, _ = best_lr(prob, "soap", noise=0.05, omega=0.01, beta2=beta2,
                   one_sided=True)
    c, _ = best_lr(prob, "coupled", noise=0.05, omega=0.01, beta2=beta2)
    print(f" beta2={beta2}: soap-1side={s:.4f} coupled={c:.4f}")

print("\n[9] State bytes per parameter (square d x d layer, stated accounting)")
for d in (1024, 4096, 8192):
    row = []
    for kind, rank in [("adam_fp32", 0), ("adam_bf16", 0), ("soap_two", 0),
                       ("soap_one", 0), ("coupled_lr", 256),
                       ("spikeflat_lr", 256)]:
        row.append(f"{kind}={state_bytes_per_param(d, rank, kind):.2f}")
    print(f" d={d} rank=256: " + "  ".join(row))
for frac in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
    d = 4096
    r = int(d * frac)
    print(f" d=4096 rank={r} ({frac:.3f}d): coupled_lr="
          f"{state_bytes_per_param(d, r, 'coupled_lr'):.2f} spikeflat="
          f"{state_bytes_per_param(d, r, 'spikeflat_lr'):.2f} (bf16 adam=4.00)")

print("\n[10] Refresh flops: full eigh vs panel subspace iteration (both factors)")
for d in (1024, 4096, 8192):
    full = refresh_flops(d)
    row = [f"full={full:.3g}"]
    for panel in (64, 256):
        row.append(f"panel{panel}={refresh_flops(d, panel):.3g} "
                   f"({full / refresh_flops(d, panel):.1f}x less)")
    print(f" d={d}: " + "  ".join(row))
# amortised refresh vs one optimizer step modelled as 4 d^2 * tokens
for d, tokens in ((1024, 4096), (4096, 4096), (8192, 4096)):
    step = 4 * d * d * tokens
    print(f" d={d} tokens/step={tokens}: full refresh every 50 steps adds "
          f"{refresh_flops(d) / 50 / step:.1%} of step flops; panel256 "
          f"{refresh_flops(d, 256) / 50 / step:.2%}")

print("\n[11] Degenerate subspace rotation: whitener invariant, diag-v is not")
rng = np.random.default_rng(7)
d = 16
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
lam = np.array([10.0] * 8 + [1.0] * 8)  # two degenerate blocks
L = (Q * lam) @ Q.T
th = 0.6
R = np.eye(d)
for i in range(0, 8, 2):
    R[i, i] = np.cos(th); R[i + 1, i + 1] = np.cos(th)
    R[i, i + 1] = -np.sin(th); R[i + 1, i] = np.sin(th)
Q2 = Q @ R
L2 = (Q2 * lam) @ Q2.T
print(f" ||L-L2||={np.linalg.norm(L - L2):.2e}  "
      f"||whitener(L)-whitener(L2)||={np.linalg.norm(whitener(L) - whitener(L2)):.2e}")
v = rng.random((d, d)) + 0.1
_, v_transported = transport_moments(np.zeros((d, d)), v, Q, Q, Q2, Q)
print(f" diag-v change under pure degenerate rotation: "
      f"rel={np.linalg.norm(v_transported - v) / np.linalg.norm(v):.3f} "
      f"(coupled moments in param coords: 0 by construction)")

print("\n[12] Subspace estimation angle vs eigen-gap (Davis-Kahan regime)")
for gap in (0.02, 0.1, 0.5, 2.0):
    lam = np.concatenate([[10.0 + gap], np.full(15, 10.0)])
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    Ltrue = (Q * lam) @ Q.T
    angs = []
    for _ in range(200):
        E = rng.standard_normal((16, 16)) * 0.05
        E = (E + E.T) / 2
        _, V = sorted_eigh(Ltrue + E)
        angs.append(subspace_angle(V[:, :1], Q[:, :1]))
    print(f" gap={gap}: mean angle={np.mean(angs):.3f} rad "
          f"(noise/gap={0.05 / gap:.2f})")

print("\n[13] EMA factor tracking lag: angle(EMA basis, true leading-6) vs beta/omega")
for omega in (0.002, 0.01, 0.03):
    row = []
    for beta2 in (0.9, 0.95, 0.99):
        rng2 = np.random.default_rng(3)
        Lema = np.eye(prob.m) * 1e-3
        angs = []
        for t in range(1, 401):
            SL = prob.noise_sqrt(t, omega)
            G = (SL @ rng2.standard_normal((prob.m, prob.n))) / np.sqrt(prob.n)
            Lema = beta2 * Lema + (1 - beta2) * (G @ G.T)
            if t > 300:
                _, V = sorted_eigh(Lema)
                angs.append(subspace_angle(V[:, :6],
                                           prob.true_leading(t, omega, 6)))
        row.append(f"beta{beta2}={np.mean(angs):.3f}")
    print(f" omega={omega}: " + "  ".join(row) + " rad")

print(f"\ntotal {time.time() - t0:.1f}s")
