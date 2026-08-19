"""Small end-to-end checks for the persisted model and Streamlit app."""

from __future__ import annotations

import unittest
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class ProjectSmokeTest(unittest.TestCase):
    def test_model_contract(self) -> None:
        bundle = joblib.load(ROOT / "model" / "dropout_model.joblib")
        model_input = pd.DataFrame([bundle["defaults"]], columns=bundle["features"])
        probability = float(bundle["pipeline"].predict_proba(model_input)[0, 1])
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertEqual(len(bundle["features"]), 16)

    def test_prediction_render(self) -> None:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.radio), 0)
        submit = next(button for button in app.button if button.label == "Hitung risiko dropout")
        submit.click().run()
        self.assertFalse(app.exception)
        rendered_markdown = " ".join(item.value for item in app.markdown)
        self.assertIn("Risiko", rendered_markdown)


if __name__ == "__main__":
    unittest.main()
