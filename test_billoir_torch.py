import unittest

import numpy as np
import torch

import billoir_reduced_new as brn
import billoir_torch as bt


class TestBilloirTorch(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)

    def test_wrap_angle_parity(self):
        test_angles = np.array([
            -4.0 * np.pi, -3.5 * np.pi, -np.pi - 0.1, -np.pi,
            -0.5, 0.0, 0.5, np.pi - 0.1, np.pi, np.pi + 0.1,
            2.0 * np.pi, 3.5 * np.pi, 10.0
        ])
        for angle in test_angles:
            np_res = brn.wrap_angle(angle)
            pt_res = bt.wrap_angle(torch.tensor(angle, dtype=torch.float64)).item()
            self.assertAlmostEqual(np_res, pt_res, places=12, msg=f"Mismatch for angle={angle}")

    def test_track_model_parity(self):
        test_vertices = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, -0.2, 10.0]),
            np.array([-25.0, 15.0, 200.0]),
        ]
        test_momenta = [
            np.array([1.5, 0.0, 1.0]),
            np.array([-0.75, 1.3, 1.0]),
            np.array([-0.75, -1.3, -2.5]),
            np.array([0.1, 0.05, 10.0]),
        ]
        charges = [1.0, -1.0]

        for v in test_vertices:
            for p in test_momenta:
                for chg in charges:
                    np_q = brn.track_model(v, p, charge=chg)
                    pt_q = bt.track_model(
                        torch.tensor(v, dtype=torch.float64),
                        torch.tensor(p, dtype=torch.float64),
                        charge=chg
                    ).numpy()
                    np.testing.assert_allclose(np_q, pt_q, rtol=1e-10, atol=1e-12)

    def test_track_params_to_momentum_parity(self):
        v = np.array([0.5, -0.2, 10.0])
        momenta = [
            np.array([1.5, 0.0, 1.0]),
            np.array([-0.75, 1.3, 1.0]),
            np.array([-0.75, -1.3, 1.0]),
        ]
        for p in momenta:
            q = brn.track_model(v, p, charge=1.0)
            np_p = brn.track_params_to_momentum(q)
            pt_p = bt.track_params_to_momentum(torch.tensor(q, dtype=torch.float64)).numpy()
            np.testing.assert_allclose(np_p, pt_p, rtol=1e-10, atol=1e-12)

    def test_compute_jacobians_parity(self):
        v = np.array([0.5, -0.2, 10.0])
        p = np.array([1.5, 0.8, 2.0])
        for chg in [1.0, -1.0]:
            q_base_np, D_np, E_np = brn.compute_jacobians_numeric(v, p, charge=chg, eps=1e-6)
            q_base_pt, D_pt, E_pt = bt.compute_jacobians_numeric(
                torch.tensor(v, dtype=torch.float64),
                torch.tensor(p, dtype=torch.float64),
                charge=chg,
                eps=1e-6
            )
            np.testing.assert_allclose(q_base_np, q_base_pt.numpy(), rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(D_np, D_pt.numpy(), rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(E_np, E_pt.numpy(), rtol=1e-9, atol=1e-11)

    def test_billoir_vertex_fit_parity_tripod(self):
        true_v = np.array([0.5, -0.2, 10.0])
        true_momenta = [
            np.array([1.5, 0.0, 1.0]),
            np.array([-0.75, 1.3, 1.0]),
            np.array([-0.75, -1.3, 1.0]),
        ]
        true_charges = [1.0, -1.0, 1.0]

        simulated_params = []
        simulated_covs = []

        for p_true, chg in zip(true_momenta, true_charges):
            q_true = brn.track_model(true_v, p_true, charge=chg)
            sigmas = np.array([0.002, 0.004, 0.001, 0.002, 0.002])
            cov = np.diag(sigmas**2)
            q_measured = q_true + np.random.normal(0, sigmas)
            simulated_params.append(q_measured)
            simulated_covs.append(cov)

        seed = [0.0, 0.0, 8.0]
        v_np, v_cov_np, track_p_np, chi2_np, ndf_np = brn.billoir_vertex_fit(
            simulated_params, simulated_covs, seed, max_iter=30, tol=1e-5
        )
        res_pt = bt.billoir_vertex_fit(
            simulated_params, simulated_covs, seed, max_iter=30, tol=1e-5
        )

        np.testing.assert_allclose(v_np, res_pt.v.numpy(), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(v_cov_np, res_pt.v_cov.numpy(), rtol=1e-8, atol=1e-9)
        self.assertAlmostEqual(chi2_np, res_pt.chi2.item(), places=7)
        self.assertEqual(ndf_np, res_pt.ndf)
        for p_n, p_t in zip(track_p_np, res_pt.track_p):
            np.testing.assert_allclose(p_n, p_t.numpy(), rtol=1e-8, atol=1e-9)

    def test_billoir_vertex_fit_diagonal_cov(self):
        true_v = np.array([-1.0, 2.0, 50.0])
        true_momenta = [
            np.array([2.0, 1.0, 5.0]),
            np.array([-1.0, -2.0, 3.0]),
        ]
        true_charges = [1.0, -1.0]

        sim_params = []
        diag_covs = []
        for p_true, chg in zip(true_momenta, true_charges):
            q_true = brn.track_model(true_v, p_true, charge=chg)
            sigmas = np.array([0.001, 0.002, 0.0005, 0.001, 0.001])
            q_measured = q_true + np.random.normal(0, sigmas)
            sim_params.append(q_measured)
            diag_covs.append(sigmas**2)

        seed = [0.0, 0.0, 45.0]
        v_np, v_cov_np, track_p_np, chi2_np, ndf_np = brn.billoir_vertex_fit(
            sim_params, diag_covs, seed, max_iter=30, tol=1e-5
        )
        res_pt = bt.billoir_vertex_fit(
            sim_params, diag_covs, seed, max_iter=30, tol=1e-5
        )

        np.testing.assert_allclose(v_np, res_pt.v.numpy(), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(v_cov_np, res_pt.v_cov.numpy(), rtol=1e-8, atol=1e-9)
        self.assertAlmostEqual(chi2_np, res_pt.chi2.item(), places=7)
        self.assertEqual(ndf_np, res_pt.ndf)

    def test_billoir_vertex_fitter_module(self):
        fitter = bt.BilloirVertexFitter(max_iter=30, tol=1e-5)
        self.assertIsInstance(fitter, torch.nn.Module)

        true_v = np.array([0.5, -0.2, 10.0])
        true_momenta = [
            np.array([1.5, 0.0, 1.0]),
            np.array([-0.75, 1.3, 1.0]),
            np.array([-0.75, -1.3, 1.0]),
        ]
        true_charges = [1.0, -1.0, 1.0]

        simulated_params = []
        simulated_covs = []

        for p_true, chg in zip(true_momenta, true_charges):
            q_true = brn.track_model(true_v, p_true, charge=chg)
            sigmas = np.array([0.002, 0.004, 0.001, 0.002, 0.002])
            cov = np.diag(sigmas**2)
            q_measured = q_true + np.random.normal(0, sigmas)
            simulated_params.append(q_measured)
            simulated_covs.append(cov)

        seed = [0.0, 0.0, 8.0]
        # Test forward pass with tuple unpacking
        v, v_cov, track_p, chi2, ndf = fitter(simulated_params, simulated_covs, seed)

        self.assertIsInstance(v, torch.Tensor)
        self.assertIsInstance(v_cov, torch.Tensor)
        self.assertIsInstance(chi2, torch.Tensor)
        self.assertEqual(v.shape, (3,))
        self.assertEqual(v_cov.shape, (3, 3))
        self.assertEqual(len(track_p), 3)
        self.assertEqual(ndf, 3)

        # Test module member methods
        q_mod = fitter.track_model(v, track_p[0], charge=1.0)
        self.assertEqual(q_mod.shape, (5,))

        p_mod = fitter.track_params_to_momentum(q_mod)
        self.assertEqual(p_mod.shape, (3,))

        q_b, D, E = fitter.compute_jacobians_numeric(v, p_mod, charge=1.0)
        self.assertEqual(D.shape, (5, 3))
        self.assertEqual(E.shape, (5, 3))

    def test_billoir_vertex_fitter_onnx_export(self):
        import os
        import onnxruntime as ort

        onnx_test_file = "test_fitter_export.onnx"
        try:
            fitter = bt.BilloirVertexFitter(max_iter=10)
            bt.export_billoir_onnx(fitter, output_path=onnx_test_file, n_sample_tracks=3, verify=True)
            self.assertTrue(os.path.exists(onnx_test_file))
            self.assertGreater(os.path.getsize(onnx_test_file), 0)

            # Test inference with 4 tracks (dynamic axes check)
            sess = ort.InferenceSession(onnx_test_file)
            dummy_tracks = np.random.randn(4, 5).astype(np.float64)
            dummy_covs = np.array([np.diag([0.002, 0.004, 0.001, 0.002, 0.002]**2) for _ in range(4)])
            dummy_v_init = np.zeros(3, dtype=np.float64)

            outputs = sess.run(
                None,
                {
                    "track_params": dummy_tracks,
                    "cov_matrices": dummy_covs,
                    "v_init": dummy_v_init,
                },
            )
            self.assertEqual(len(outputs), 5)
            self.assertEqual(outputs[0].shape, (3,))
            self.assertEqual(outputs[1].shape, (3, 3))
            self.assertEqual(outputs[2].shape, (4, 3))
        finally:
            if os.path.exists(onnx_test_file):
                os.remove(onnx_test_file)


if __name__ == "__main__":
    unittest.main()
