import math
import tempfile
import unittest
import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning

from src import risk
from tests.helpers import GOOD, RISKY, build_model


class LogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()
        cls.data = risk.load_data()
        cls.X_train = risk.split_data(cls.data)[0]

    def test_matches_notebook_results(self):
        scores = risk.test_metrics(self.model, self.data)
        self.assertEqual(scores["confusion"].tolist(), [[314, 34], [72, 80]])
        self.assertAlmostEqual(scores["Accuracy"], 0.7880, 4)
        self.assertAlmostEqual(scores["Macro F1"], 0.7285, 4)
        self.assertAlmostEqual(scores["ROC-AUC"], 0.8314, 4)

    def test_good_and_risky_students(self):
        self.assertEqual(risk.predict(self.model, GOOD)[0], 0)
        self.assertEqual(risk.predict(self.model, RISKY)[0], 1)

    def test_missing_fields(self):
        self.assertEqual(len(risk.validate({})), len(risk.FEATURES))
        for name in risk.FEATURES:
            self.assertEqual(len(risk.validate(dict(GOOD, **{name: None}))), 1, name)

    def test_invalid_values(self):
        for name, (low, high) in risk.LIMITS.items():
            for bad in (low - 1, high + 1, "abc", float("nan"), float("inf")):
                self.assertTrue(risk.validate(dict(GOOD, **{name: bad})), (name, bad))
            for edge in (low, high):
                self.assertEqual(risk.validate(dict(GOOD, **{name: edge})), [])
        self.assertTrue(risk.validate(dict(GOOD, program="BSXX")))
        with self.assertRaises(ValueError):
            risk.predict(self.model, dict(GOOD, attendance_rate=500))

    def test_unusual_values_warn(self):
        self.assertEqual(risk.unusual_values(GOOD, self.X_train), [])
        self.assertEqual(len(risk.unusual_values(dict(GOOD, attendance_rate=5), self.X_train)), 1)

    def test_explanation_adds_up_to_the_prediction(self):
        pre = self.model.named_steps["preprocessor"]
        classifier = self.model.named_steps["classifier"]
        average = pre.transform(self.X_train)
        average = average.toarray() if hasattr(average, "toarray") else average
        base = classifier.intercept_[0] + classifier.coef_[0] @ average.mean(axis=0)
        for student in (GOOD, RISKY):
            score = base + sum(v for _, v in risk.explain(self.model, student, self.X_train))
            self.assertAlmostEqual(1 / (1 + math.exp(-score)),
                                   risk.predict(self.model, student)[1], 8)

    def test_model_load_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "broken.joblib"
            broken.write_bytes(b"not a model")
            wrong = Path(folder) / "wrong.joblib"
            joblib.dump({"a": 1}, wrong)
            for path in (broken, wrong, Path(folder) / "missing.joblib"):
                with self.assertRaises(risk.ModelLoadError):
                    risk.load_model(path)

    def test_committed_model(self):
        with warnings.catch_warnings():
            # A scikit-learn version different from the one that saved the model fails here.
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = risk.load_model(risk.DEFAULT_MODEL_PATH)
        scores = risk.test_metrics(model, self.data)
        self.assertEqual(scores["confusion"].tolist(), [[314, 34], [72, 80]])
        self.assertAlmostEqual(scores["ROC-AUC"], 0.8314, 4)
        self.assertAlmostEqual(risk.predict(model, GOOD)[1], 0.009, 3)
        self.assertAlmostEqual(risk.predict(model, RISKY)[1], 0.994, 3)


if __name__ == "__main__":
    unittest.main()
