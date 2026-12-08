"""Pipeline parity tests for the GUI feature builder and saved final model."""

from __future__ import annotations

import unittest
import warnings

import joblib
import numpy as np
import pandas as pd

import gui_app
import improve_models


class GuiPipelineTests(unittest.TestCase):
    """Ensure GUI inputs reproduce the model's saved test-set feature rows."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.test_rows = pd.read_csv(gui_app.TEST_CSV)
        cls.valid_input = cls.test_rows.iloc[0].to_dict()

    def test_random_test_rows_match_saved_model_predictions(self) -> None:
        processed_dir = gui_app.PROCESSED_DIR
        test_rows = self.test_rows
        X_test = np.load(processed_dir / "X_test.npy")
        assets = gui_app._load_assets()
        preprocessing = assets["preprocessing"]
        model_metadata = assets["model_metadata"]
        model = assets["model"]

        self.assertEqual(len(test_rows), len(X_test))
        indices = np.random.default_rng(2025).choice(
            len(test_rows),
            size=20,
            replace=False,
        )
        original_columns = list(preprocessing["feature_columns"])
        if model_metadata["feature_set"] == "engineered":
            expected_X, names = improve_models.add_current_scan_features(
                X_test[indices],
                original_columns,
            )
            self.assertEqual(names, list(model_metadata["feature_columns"]))
        else:
            expected_X = X_test[indices]

        expected_predictions = model.predict(expected_X)
        actual_predictions: list[int] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for index in indices:
                row = test_rows.iloc[index]
                gui_features = gui_app.build_features(row.to_dict())
                actual_predictions.append(int(model.predict(gui_features)[0]))

        np.testing.assert_array_equal(
            np.asarray(actual_predictions),
            expected_predictions,
        )

    def test_rejects_invalid_numeric_inputs(self) -> None:
        invalid_cases = (
            ("IRF", ""),
            ("IRF", "not-a-number"),
            ("SRF", "-1"),
            ("Neurosensory", "0"),
            ("RPE", "0"),
        )
        for field, value in invalid_cases:
            with self.subTest(field=field, value=value):
                raw = dict(self.valid_input)
                raw[field] = value
                with self.assertRaises(ValueError):
                    gui_app.build_features(raw)

    def test_warns_but_allows_values_above_training_percentile(self) -> None:
        raw = dict(self.valid_input)
        raw["Neurosensory"] = (
            gui_app._load_assets()["training_stats"]["Neurosensory"]["maximum"] * 100
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            features = gui_app.build_features(raw)
        self.assertEqual(features.shape[0], 1)
        self.assertTrue(
            any("99.9th percentile" in str(warning.message) for warning in caught)
        )

    def test_each_class_example_has_valid_probabilities(self) -> None:
        examples = gui_app._load_examples()
        self.assertEqual(set(examples), set(gui_app.TARGET_ORDER))
        for true_class, row in examples.items():
            with self.subTest(true_class=true_class):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    predicted, probabilities = gui_app.predict_grouped_va(row)
                self.assertIn(predicted, gui_app.TARGET_ORDER)
                self.assertEqual(list(probabilities), gui_app.TARGET_ORDER)
                self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
