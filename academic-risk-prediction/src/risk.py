"""Logic used by the web app. Nothing here trains or changes the model."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "S1_student_academic_risk.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "student_academic_risk_pipeline.joblib"

DISCLAIMER = ("Predictions are for educational purposes only and should not be used "
              "as the sole basis for actual academic decisions.")

# Column order must match the notebook.
FEATURES = ["program", "year_level", "shs_strand", "shs_gwa", "attendance_rate",
            "weekly_study_hours", "works_part_time", "commute_minutes",
            "internet_access", "monthly_family_income", "lms_logins_per_week",
            "avg_quiz_score", "scholarship"]

LABELS = {
    "program": "Program", "year_level": "Year level", "shs_strand": "SHS strand",
    "shs_gwa": "SHS general weighted average", "attendance_rate": "Attendance rate (%)",
    "weekly_study_hours": "Study hours per week", "works_part_time": "Works part-time",
    "commute_minutes": "Commute time (minutes)", "internet_access": "Internet access",
    "monthly_family_income": "Monthly family income",
    "lms_logins_per_week": "LMS logins per week", "avg_quiz_score": "Average quiz score",
    "scholarship": "Has a scholarship",
}

CHOICES = {
    "program": ["BSIT", "BSCS", "BSIS", "BSEMC"],
    "year_level": [1, 2, 3, 4],
    "shs_strand": ["STEM", "TVL", "ABM", "HUMSS", "GAS"],
    "works_part_time": ["No", "Yes"],
    "internet_access": ["Home WiFi", "Mobile Data"],
    "monthly_family_income": ["Below 10k", "10k-20k", "20k-40k", "40k-80k", "Above 80k"],
    "scholarship": ["No", "Yes"],
}

# Values outside these limits are rejected as invalid.
LIMITS = {
    "shs_gwa": (60.0, 100.0),
    "attendance_rate": (0.0, 100.0),
    "weekly_study_hours": (0.0, 100.0),
    "commute_minutes": (0.0, 600.0),
    "lms_logins_per_week": (0.0, 100.0),
    "avg_quiz_score": (0.0, 100.0),
}


class ModelLoadError(Exception):
    """The saved model is missing or cannot be used."""


def model_path():
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model(path=None):
    path = Path(path) if path else model_path()
    if not path.is_file():
        raise ModelLoadError("The model file was not found.")
    try:
        model = joblib.load(path)
        model.named_steps["preprocessor"]
        model.named_steps["classifier"].coef_
        if list(model.feature_names_in_) != FEATURES:
            raise ValueError("unexpected input columns")
    except Exception as error:
        raise ModelLoadError("The model file is damaged or not compatible.") from error
    return model


def load_data():
    return pd.read_csv(DATA_PATH)


def split_data(df):
    """Same 80/20 stratified split as the notebook."""
    X, y = df[FEATURES], df["at_risk"]
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def validate(values):
    """Return a list of error messages. An empty list means the input is valid."""
    errors = []
    for name in FEATURES:
        value = values.get(name)
        label = LABELS[name]
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{label} is required.")
        elif name in LIMITS:
            low, high = LIMITS[name]
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{label} must be a number.")
                continue
            if not np.isfinite(number) or not low <= number <= high:
                errors.append(f"{label} must be from {low:g} to {high:g}.")
        elif value not in CHOICES[name]:
            errors.append(f"{label} has an invalid choice.")
    return errors


def unusual_values(values, X_train):
    """Warn about valid values the model never saw during training."""
    notes = []
    for name in LIMITS:
        low, high = X_train[name].min(), X_train[name].max()
        if not low <= float(values[name]) <= high:
            notes.append(f"{LABELS[name]} is outside the training range "
                         f"({low:g} to {high:g}), so this prediction is less reliable.")
    return notes


def to_row(values):
    row = dict(values)
    for name in ("works_part_time", "scholarship"):
        row[name] = 1 if row[name] == "Yes" else 0
    return pd.DataFrame([row], columns=FEATURES)


def predict(model, values):
    """Return (predicted class, probability of being at risk)."""
    errors = validate(values)
    if errors:
        raise ValueError(" ".join(errors))
    row = to_row(values)
    return int(model.predict(row)[0]), float(model.predict_proba(row)[0, 1])


def explain(model, values, X_train):
    """How much each input moved this score compared with the average training student.

    Logistic Regression adds up (weight x value). For each processed column we take
    weight x (student value - training average), then add the columns that came
    from the same original input. Positive numbers push toward At Risk.
    """
    pre = model.named_steps["preprocessor"]
    weights = model.named_steps["classifier"].coef_[0]

    def dense(X):
        out = pre.transform(X)
        return out.toarray() if hasattr(out, "toarray") else np.asarray(out)

    parts = weights * (dense(to_row(values))[0] - dense(X_train).mean(axis=0))
    totals = dict.fromkeys(FEATURES, 0.0)
    for column, part in zip(pre.get_feature_names_out(), parts):
        name = column.split("__", 1)[1]
        # One-hot columns look like "program_BSIT".
        source = next(f for f in FEATURES if name == f or name.startswith(f + "_"))
        totals[source] += float(part)
    return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)


def test_metrics(model, df):
    """Score the saved model on the notebook's untouched test set."""
    _, X_test, _, y_test = split_data(df)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision (At Risk)": precision_score(y_test, predicted),
        "Recall (At Risk)": recall_score(y_test, predicted),
        "F1 (At Risk)": f1_score(y_test, predicted),
        "F1 (Not At Risk)": f1_score(y_test, predicted, pos_label=0),
        "Macro F1": f1_score(y_test, predicted, average="macro"),
        "ROC-AUC": roc_auc_score(y_test, probability),
        "confusion": confusion_matrix(y_test, predicted),
    }
