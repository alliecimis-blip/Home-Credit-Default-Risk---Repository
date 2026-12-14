import unittest

import numpy as np
import pandas as pd

from src.modeling import fit_logistic_baseline, score_binary_probabilities


class ModelingTests(unittest.TestCase):
    def test_logistic_baseline_fits_and_scores_validation_data(self):
        X_train = pd.DataFrame(
            {
                "income": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
                "contract": ["cash", "cash", "revolving", "cash", "revolving", "cash", "revolving", "cash"],
            }
        )
        y_train = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        X_validation = pd.DataFrame(
            {
                "income": [15.0, 35.0, 55.0, 75.0],
                "contract": ["cash", "revolving", "cash", "revolving"],
            }
        )
        y_validation = pd.Series([0, 0, 1, 1])

        _, probabilities, metrics = fit_logistic_baseline(
            X_train, y_train, X_validation, y_validation
        )

        self.assertEqual(probabilities.shape, (4,))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(
            set(metrics), {"ROC AUC", "PR AUC", "Log Loss", "Brier Score"}
        )

    def test_probability_scorer_rejects_mismatched_lengths(self):
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            score_binary_probabilities(pd.Series([0, 1]), np.array([0.25]))


if __name__ == "__main__":
    unittest.main()
