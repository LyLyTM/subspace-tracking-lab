import unittest

import numpy as np

from subspace_lab.core import (Problem, panel_refresh, refresh_flops,
                               run_optimizer, sorted_eigh,
                               state_bytes_per_param, subspace_angle,
                               transport_moments, whitener)


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        d = 12
        Q, _ = np.linalg.qr(self.rng.standard_normal((d, d)))
        self.Q = Q
        self.lam = np.logspace(2, 0, d)
        self.L = (Q * self.lam) @ Q.T

    def test_panel_refresh_orthonormal(self):
        Qnew = panel_refresh(self.L, np.eye(12), 4)
        np.testing.assert_allclose(Qnew.T @ Qnew, np.eye(12), atol=1e-10)

    def test_panel_full_equals_eigh(self):
        np.testing.assert_allclose(
            np.abs(panel_refresh(self.L, np.eye(12), 12)),
            np.abs(sorted_eigh(self.L)[1]), atol=1e-10)

    def test_panel_top_block_is_exact_leading(self):
        Qnew = panel_refresh(self.L, np.eye(12), 4)
        self.assertAlmostEqual(subspace_angle(Qnew[:, :4], self.Q[:, :4]),
                               0.0, places=6)

    def test_subspace_angle_identical_and_orthogonal(self):
        self.assertAlmostEqual(subspace_angle(self.Q[:, :3], self.Q[:, :3]),
                               0.0, places=6)
        self.assertAlmostEqual(subspace_angle(self.Q[:, :3], self.Q[:, 3:6]),
                               np.pi / 2, places=8)

    def test_whitener_identity_plus_complement_is_identity(self):
        W = whitener(self.L, rank=4, mode="identity_plus")
        comp = self.Q[:, 4:]
        np.testing.assert_allclose(W @ comp, comp, atol=1e-10)

    def test_whitener_truncated_annihilates_complement(self):
        W = whitener(self.L, rank=4, mode="truncated")
        np.testing.assert_allclose(W @ self.Q[:, 4:], 0.0, atol=1e-10)

    def test_whitener_full_rank_modes_agree(self):
        np.testing.assert_allclose(whitener(self.L, 12, "identity_plus"),
                                   whitener(self.L, 12, "truncated"),
                                   atol=1e-10)
        np.testing.assert_allclose(whitener(self.L), whitener(self.L, 99),
                                   atol=1e-10)

    def test_whitener_geometric_mean_eigenvalue_one(self):
        w = np.linalg.eigvalsh(whitener(self.L))
        self.assertAlmostEqual(float(np.exp(np.mean(np.log(w)))), 1.0,
                               places=8)

    def test_whitener_invariant_under_degenerate_rotation(self):
        d = 8
        Q, _ = np.linalg.qr(self.rng.standard_normal((d, d)))
        lam = np.array([10.0] * 4 + [1.0] * 4)
        th = 0.7
        R = np.eye(d)
        R[0, 0] = R[1, 1] = np.cos(th)
        R[0, 1] = -np.sin(th); R[1, 0] = np.sin(th)
        L1 = (Q * lam) @ Q.T
        L2 = ((Q @ R) * lam) @ (Q @ R).T
        np.testing.assert_allclose(whitener(L1), whitener(L2), atol=1e-10)


class TestTransport(unittest.TestCase):
    def test_first_moment_transport_exact(self):
        rng = np.random.default_rng(1)
        m, n = 6, 5
        QL, _ = np.linalg.qr(rng.standard_normal((m, m)))
        QR, _ = np.linalg.qr(rng.standard_normal((n, n)))
        QL2, _ = np.linalg.qr(rng.standard_normal((m, m)))
        QR2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        mm = rng.standard_normal((m, n))
        vv = rng.random((m, n))
        mm_new, _ = transport_moments(mm, vv, QL, QR, QL2, QR2)
        np.testing.assert_allclose(QL2 @ mm_new @ QR2.T, QL @ mm @ QR.T,
                                   atol=1e-10)

    def test_second_moment_transport_under_independence(self):
        # (R^2)^T v is exact when the old-basis gradient components are
        # independent with variances v; correlated components make it an
        # approximation (the diagonal discards cross terms).
        rng = np.random.default_rng(2)
        m, n = 5, 4
        QL, _ = np.linalg.qr(rng.standard_normal((m, m)))
        QL2, _ = np.linalg.qr(rng.standard_normal((m, m)))
        v_old = rng.random((m, n)) + 0.1
        _, v_new = transport_moments(np.zeros((m, n)), v_old,
                                     QL, np.eye(n), QL2, np.eye(n))
        R = QL.T @ QL2
        np.testing.assert_allclose(v_new, (R ** 2).T @ v_old, atol=1e-12)
        # total second-moment mass is preserved
        self.assertAlmostEqual(float(v_new.sum()), float(v_old.sum()),
                               places=10)

    def test_transport_identity_basis_unchanged(self):
        rng = np.random.default_rng(3)
        Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        mm, vv = rng.standard_normal((6, 6)), rng.random((6, 6))
        mm2, vv2 = transport_moments(mm, vv, Q, Q, Q, Q)
        np.testing.assert_allclose(mm2, mm, atol=1e-12)
        np.testing.assert_allclose(vv2, vv, atol=1e-12)


class TestAccounting(unittest.TestCase):
    def test_bytes_spikeflat_below_bf16_at_rank_256_d4096(self):
        self.assertLess(state_bytes_per_param(4096, 256, "spikeflat_lr"),
                        state_bytes_per_param(4096, 256, "adam_bf16"))

    def test_bytes_coupled_lr_never_below_bf16(self):
        for d in (1024, 4096, 8192):
            self.assertGreater(state_bytes_per_param(d, 256, "coupled_lr"),
                               4.0)

    def test_bytes_decrease_with_width_at_fixed_rank(self):
        vals = [state_bytes_per_param(d, 256, "spikeflat_lr")
                for d in (1024, 4096, 8192)]
        self.assertTrue(vals[0] > vals[1] > vals[2])

    def test_panel_refresh_cheaper_and_gap_grows_with_width(self):
        for d in (1024, 4096, 8192):
            self.assertLess(refresh_flops(d, 256), refresh_flops(d))
        ratio = [refresh_flops(d) / refresh_flops(d, 256)
                 for d in (1024, 4096, 8192)]
        self.assertTrue(ratio[0] < ratio[1] < ratio[2])


class TestOptimizers(unittest.TestCase):
    def setUp(self):
        self.prob = Problem()

    def test_all_kinds_reduce_loss(self):
        init = self.prob.loss(np.zeros((self.prob.m, self.prob.n)))
        for kind, lr in (("adam", 0.01), ("soap", 0.02),
                         ("soap_panel", 0.02), ("soap_lr", 0.02),
                         ("coupled", 0.01), ("coupled_lr", 0.01)):
            out = run_optimizer(self.prob, kind, steps=300, lr=lr,
                                noise=0.05)
            self.assertLess(out["tail"], init * 0.001, kind)

    def test_truncated_whitener_stalls(self):
        full = run_optimizer(self.prob, "coupled_lr", steps=150, lr=0.01,
                             noise=0.05, rank=4)["tail"]
        trunc = run_optimizer(self.prob, "coupled_trunc", steps=150, lr=0.01,
                              noise=0.05, rank=4)["tail"]
        self.assertGreater(trunc, 10 * full)

    def test_no_transport_hurts_at_frequent_refresh(self):
        a = run_optimizer(self.prob, "soap", steps=300, lr=0.01, noise=0.05,
                          omega=0.01, refresh=5, one_sided=True)["tail"]
        b = run_optimizer(self.prob, "soap_notransport", steps=300, lr=0.01,
                          noise=0.05, omega=0.01, refresh=5,
                          one_sided=True)["tail"]
        self.assertGreater(b, 1.3 * a)

    def test_deterministic_per_seed(self):
        a = run_optimizer(self.prob, "coupled", steps=50, seed=5)["tail"]
        b = run_optimizer(self.prob, "coupled", steps=50, seed=5)["tail"]
        self.assertEqual(a, b)

    def test_noise_basis_rotates_with_omega(self):
        S0 = self.prob.noise_sqrt(0, 0.01)
        S1 = self.prob.noise_sqrt(100, 0.01)
        self.assertGreater(np.linalg.norm(S0 - S1), 0.1)
        np.testing.assert_allclose(self.prob.noise_sqrt(100, 0.0), S0,
                                   atol=1e-12)


if __name__ == "__main__":
    unittest.main()
