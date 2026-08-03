import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import hy_spread_analysis as analysis


class AnalysisTests(unittest.TestCase):
    def test_changes_convert_percentages_to_basis_points(self):
        index = pd.to_datetime(["2026-01-01", "2026-01-02"])
        levels = pd.DataFrame(
            {
                "HY_OAS": [3.00, 3.05],
                "IG_OAS": [1.00, 1.02],
                "Y10": [4.00, 4.01],
                "Y2": [3.50, 3.48],
                "SLOPE": [0.50, 0.53],
                "VIX": [15.0, 16.5],
            },
            index=index,
        )
        changes = analysis.to_changes(levels)
        self.assertAlmostEqual(changes.iloc[0]["d_HY_OAS"], 5.0)
        self.assertAlmostEqual(changes.iloc[0]["d_IG_OAS"], 2.0)
        self.assertAlmostEqual(changes.iloc[0]["d_VIX"], 1.5)

    def test_decomposition_separates_intercept_and_reconciles(self):
        index = pd.to_datetime(["2026-01-02", "2026-01-05"])
        recent = pd.DataFrame(
            {
                "d_HY_OAS": [4.0, -1.0],
                "d_IG_OAS": [1.0, 0.0],
                "d_VIX": [0.0, 1.0],
                "d_Y10": [0.0, 0.0],
                "d_SLOPE": [0.0, 0.0],
            },
            index=index,
        )
        model = SimpleNamespace(
            params=pd.Series(
                {
                    "const": 0.5,
                    "d_IG_OAS": 2.0,
                    "d_VIX": 1.0,
                    "d_Y10": 0.0,
                    "d_SLOPE": 0.0,
                }
            )
        )
        result = analysis.decompose(model, recent)
        np.testing.assert_allclose(result["actual"], result["fitted"] + result["residual"])
        self.assertAlmostEqual(result["intercept"].sum(), 1.0)
        self.assertAlmostEqual(result["residual"].sum(), -1.0)

    def test_summary_reconciles_components_to_actual(self):
        daily = pd.DataFrame(
            {
                "intercept": [-1.0],
                "d_IG_OAS": [2.0],
                "d_VIX": [1.0],
                "d_Y10": [-0.5],
                "d_SLOPE": [-0.5],
                "factor_fitted": [2.0],
                "fitted": [1.0],
                "actual": [3.0],
                "residual": [2.0],
                "factor_only_error": [1.0],
            }
        )
        summary = analysis.decomposition_summary(daily)
        self.assertAlmostEqual(summary.loc["Model-implied move", "contribution_bps"], 1.0)
        self.assertAlmostEqual(summary.loc["Actual HY OAS move", "contribution_bps"], 3.0)
        self.assertAlmostEqual(summary.loc["Factor-only gap", "contribution_bps"], 1.0)

    def test_nonlinear_beta_test_recovers_state_dependence(self):
        rng = np.random.default_rng(11)
        dates = pd.bdate_range("2024-01-02", periods=500)
        changes = pd.DataFrame(index=dates)
        changes["d_IG_OAS"] = rng.normal(0, 1, len(dates))
        changes["d_VIX"] = rng.normal(0, 1, len(dates))
        changes["d_Y10"] = rng.normal(0, 1, len(dates))
        changes["d_SLOPE"] = rng.normal(0, 1, len(dates))
        changes["HY_LEVEL_LAG"] = rng.uniform(2.5, 5.0, len(dates))
        pre = dates < "2025-07-01"
        centred = changes["HY_LEVEL_LAG"] - changes.loc[pre, "HY_LEVEL_LAG"].mean()
        changes["d_HY_OAS"] = (
            2.0 * changes["d_IG_OAS"]
            + 1.25 * changes["d_IG_OAS"] * centred
            + rng.normal(0, 0.15, len(dates))
        )

        model, comparison = analysis.nonlinear_beta_test(changes, "2025-07-01")

        self.assertGreater(model.params["d_IG_x_HY_LEVEL"], 1.0)
        self.assertLess(model.pvalues["d_IG_x_HY_LEVEL"], 0.05)
        self.assertGreater(
            comparison.loc["State-dependent IG beta", "oos_r2"],
            comparison.loc["Baseline linear", "oos_r2"],
        )

    def test_exact_sign_test_matches_binomial_result(self):
        residuals = pd.Series([1.0] * 15 + [-1.0] * 5)

        result = analysis.exact_sign_test(residuals)

        self.assertEqual(result["observations"], 20)
        self.assertEqual(result["positive_residuals"], 15)
        self.assertAlmostEqual(result["two_sided_binomial_p_value"], 0.0413894653)


if __name__ == "__main__":
    unittest.main()
