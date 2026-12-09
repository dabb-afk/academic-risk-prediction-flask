"""Builds a stand-in model with the notebook's recipe, for tests only."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import risk


def build_model():
    numeric = ["year_level", "shs_gwa", "attendance_rate", "weekly_study_hours",
               "commute_minutes", "lms_logins_per_week", "avg_quiz_score"]
    categorical = ["program", "shs_strand", "internet_access", "monthly_family_income"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ("binary", "passthrough", ["works_part_time", "scholarship"]),
    ])
    model = Pipeline([("preprocessor", pre),
                      ("classifier", LogisticRegression(C=1, solver="liblinear",
                                                        max_iter=2000, random_state=42))])
    X_train, _, y_train, _ = risk.split_data(risk.load_data())
    return model.fit(X_train, y_train)


GOOD = dict(program="BSIT", year_level=2, shs_strand="STEM", shs_gwa=90.0,
            attendance_rate=97.0, weekly_study_hours=18.0, works_part_time="No",
            commute_minutes=20.0, internet_access="Home WiFi",
            monthly_family_income="40k-80k", lms_logins_per_week=18.0,
            avg_quiz_score=90.0, scholarship="Yes")

RISKY = dict(GOOD, attendance_rate=55.0, weekly_study_hours=2.0, works_part_time="Yes",
             commute_minutes=120.0, internet_access="Mobile Data",
             monthly_family_income="Below 10k", lms_logins_per_week=4.0,
             avg_quiz_score=55.0, scholarship="No")
