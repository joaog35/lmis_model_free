"""Testes dos dois sistemas do experimento LQR."""
import unittest

import cvxpy as cp
import numpy as np

from scripts.lqr_data_experiment import REFERENCES, parse_args, run_system


class LQRDataExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = parse_args([])
        cls.results = [run_system(index, cls.args) for index in range(len(REFERENCES))]

    def test_coleta_e_riccati(self):
        for (report, curves), expected in zip(self.results, REFERENCES):
            with self.subTest(sistema=report["sistema"]):
                data = report["dados"]
                ref = report["metodos"]["riccati"]
                self.assertEqual(data["posto"], 8)
                self.assertEqual(len(data["valores_singulares"]), 8)
                self.assertLess(data["residuo_projecao"], self.args.residual_tol)
                self.assertLess(data["residuo_dinamica"], self.args.residual_tol)
                self.assertEqual(ref["resultado"], "validado")
                np.testing.assert_allclose(
                    [data["rho_A"], ref["tr_P_star"], ref["J_star"], ref["J_coleta_mais_J_star"]],
                    expected, atol=5.1e-9, rtol=0)
                self.assertAlmostEqual(curves["riccati"]["apos_coleta"][8], data["custo_coleta"])

    def test_solucoes_otimas(self):
        expected_errors = {
            "proposta": {"Gamma", "P_bar", "P_K", "K", "tr_Gamma", "custo_direto"},
            "original": {"W", "P_H", "P_K", "K", "custo_direto"},
            "epigrafica": {"Gamma", "P_bar", "P_K", "K", "tr_Gamma", "H", "W_H", "custo_direto"},
        }
        for report, _ in self.results:
            for method, keys in expected_errors.items():
                with self.subTest(sistema=report["sistema"], metodo=method):
                    row = report["metodos"][method]
                    self.assertEqual(row["resultado"], "validado")
                    self.assertIn(row["status"], (cp.OPTIMAL, cp.OPTIMAL_INACCURATE))
                    self.assertLess(row["rho_malha_fechada"], 1)
                    self.assertLessEqual(row["residuo_maximo"], self.args.residual_tol)
                    self.assertTrue(keys <= row["erros_riccati"].keys())
                    self.assertLessEqual(max(row["erros_riccati"].values()), self.args.opt_tol)

    def test_limites_fixados(self):
        for report, _ in self.results:
            with self.subTest(sistema=report["sistema"]):
                upper = report["metodos"]["gamma_mais"]
                lower = report["metodos"]["gamma_menos"]
                self.assertEqual(upper["resultado"], "validado")
                self.assertEqual(upper["objetivo"], 0.)
                self.assertLess(upper["rho_malha_fechada"], 1.)
                self.assertLess(upper["custo_direto"], upper["limite_direto"])
                self.assertEqual(len(upper["ordem_loewner"]), 3)
                for metric in upper["ordem_loewner"].values():
                    self.assertLessEqual(metric["violacao_escala_par"], self.args.residual_tol)
                self.assertEqual(lower["status"], cp.INFEASIBLE)
                self.assertEqual(lower["resultado"], "validado")
                self.assertLess(lower["lambda_max_Gamma_menos_P_star"], 0.)
                self.assertLess(lower["limite_direto"], lower["J_star"])

    def test_viabilidade_admite_ganho_subotimo(self):
        for report, _ in self.results:
            methods = report["metodos"]
            feasible = methods["gamma_mais"]
            optimal = methods["riccati"]
            with self.subTest(sistema=report["sistema"]):
                self.assertEqual(feasible["resultado"], "validado")
                self.assertEqual(feasible["objetivo"], 0.)
                self.assertGreater(feasible["erros_riccati"]["K"], self.args.opt_tol)
                for panel in ("direto", "apos_coleta"):
                    with self.subTest(painel=panel):
                        cost_key = f"custo_{panel}"
                        reference_cost = optimal[cost_key]
                        gap = (feasible[cost_key] - reference_cost) / max(1., abs(reference_cost))
                        self.assertGreater(gap, self.args.residual_tol)
                        self.assertLessEqual(feasible[cost_key], feasible[f"limite_{panel}"])

    def test_curvas_e_caudas(self):
        for report, curves in self.results:
            for method in ("riccati", "proposta", "original", "gamma_mais"):
                with self.subTest(sistema=report["sistema"], metodo=method):
                    row = report["metodos"][method]
                    for panel, curve in curves[method].items():
                        self.assertEqual(len(curve), self.args.horizon + 1)
                        self.assertEqual(curve[0], 0.)
                        self.assertTrue(np.all(np.diff(curve) >= 0.))
                        self.assertAlmostEqual(curve[-1] + row[f"cauda_{panel}"],
                                               row[f"custo_{panel}"], places=10)
                    np.testing.assert_array_equal(
                        curves[method]["apos_coleta"][:9], curves["riccati"]["apos_coleta"][:9])


if __name__ == "__main__":
    unittest.main()
