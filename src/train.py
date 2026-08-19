"""Train and persist the early-warning dropout model and dashboard dataset."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "student_data.csv"
MODEL_DIR = ROOT / "model"
PROCESSED_DIR = ROOT / "data" / "processed"

# Enrollment and first-semester information only. This keeps the warning useful
# before the final student outcome is known and makes the form manageable.
FEATURES = [
    "Age at enrollment",
    "Admission grade",
    "Previous qualification (grade)",
    "Application order",
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]

COURSE_LABELS = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

# The Dicoding copy uses machine-friendly underscore names. Internally we keep
# human-readable names because they are clearer in charts and prediction forms.
DICODING_COLUMN_ALIASES = {
    "Marital_status": "Marital status",
    "Application_mode": "Application mode",
    "Application_order": "Application order",
    "Daytime_evening_attendance": "Daytime/evening attendance",
    "Previous_qualification": "Previous qualification",
    "Previous_qualification_grade": "Previous qualification (grade)",
    "Mothers_qualification": "Mother's qualification",
    "Fathers_qualification": "Father's qualification",
    "Mothers_occupation": "Mother's occupation",
    "Fathers_occupation": "Father's occupation",
    "Admission_grade": "Admission grade",
    "Educational_special_needs": "Educational special needs",
    "Tuition_fees_up_to_date": "Tuition fees up to date",
    "Scholarship_holder": "Scholarship holder",
    "Age_at_enrollment": "Age at enrollment",
    "Curricular_units_1st_sem_credited": "Curricular units 1st sem (credited)",
    "Curricular_units_1st_sem_enrolled": "Curricular units 1st sem (enrolled)",
    "Curricular_units_1st_sem_evaluations": "Curricular units 1st sem (evaluations)",
    "Curricular_units_1st_sem_approved": "Curricular units 1st sem (approved)",
    "Curricular_units_1st_sem_grade": "Curricular units 1st sem (grade)",
    "Curricular_units_1st_sem_without_evaluations": "Curricular units 1st sem (without evaluations)",
    "Curricular_units_2nd_sem_credited": "Curricular units 2nd sem (credited)",
    "Curricular_units_2nd_sem_enrolled": "Curricular units 2nd sem (enrolled)",
    "Curricular_units_2nd_sem_evaluations": "Curricular units 2nd sem (evaluations)",
    "Curricular_units_2nd_sem_approved": "Curricular units 2nd sem (approved)",
    "Curricular_units_2nd_sem_grade": "Curricular units 2nd sem (grade)",
    "Curricular_units_2nd_sem_without_evaluations": "Curricular units 2nd sem (without evaluations)",
    "Unemployment_rate": "Unemployment rate",
    "Inflation_rate": "Inflation rate",
    "Status": "Target",
}


def load_data(path: Path | str = DEFAULT_DATA) -> pd.DataFrame:
    """Load the semicolon-separated Dicoding dataset and normalize column names."""
    frame = pd.read_csv(path, sep=";")
    frame.columns = frame.columns.str.strip()
    frame = frame.rename(columns=DICODING_COLUMN_ALIASES)
    if "Target" not in frame.columns:
        raise ValueError("Kolom target 'Target' tidak ditemukan pada dataset.")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Fitur wajib tidak ditemukan: {missing}")
    return frame


def build_dashboard_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Add readable, decision-oriented columns used by the dashboard."""
    dashboard = frame.copy()
    dashboard.insert(0, "Student ID", np.arange(1, len(dashboard) + 1))
    dashboard["Course name"] = (
        dashboard["Course"].map(COURSE_LABELS).fillna("Course " + dashboard["Course"].astype(str))
    )
    dashboard["Dropout flag"] = (dashboard["Target"] == "Dropout").astype(int)
    dashboard["Financial risk"] = np.where(
        (dashboard["Debtor"] == 1) | (dashboard["Tuition fees up to date"] == 0),
        "At risk",
        "Stable",
    )
    dashboard["Scholarship"] = dashboard["Scholarship holder"].map({0: "No", 1: "Yes"})
    dashboard["Gender label"] = dashboard["Gender"].map({0: "Female", 1: "Male"})
    dashboard["Attendance"] = dashboard["Daytime/evening attendance"].map(
        {0: "Evening", 1: "Daytime"}
    )
    dashboard["Age group"] = pd.cut(
        dashboard["Age at enrollment"],
        bins=[0, 20, 25, 30, 40, np.inf],
        labels=["<=20", "21-25", "26-30", "31-40", ">40"],
        include_lowest=True,
    ).astype(str)

    enrolled = dashboard["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
    dashboard["1st sem approval rate"] = (
        dashboard["Curricular units 1st sem (approved)"] / enrolled
    ).fillna(0).clip(0, 1)
    enrolled_2 = dashboard["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)
    dashboard["2nd sem approval rate"] = (
        dashboard["Curricular units 2nd sem (approved)"] / enrolled_2
    ).fillna(0).clip(0, 1)
    return dashboard


def _metric_dict(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_dropout": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_dropout": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_dropout": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": matrix.tolist(),
    }


def _choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the validation threshold with the best dropout F1 score."""
    candidates = np.arange(0.20, 0.71, 0.01)
    scored = [
        (f1_score(y_true, probabilities >= threshold, zero_division=0), threshold)
        for threshold in candidates
    ]
    return float(max(scored, key=lambda value: (value[0], -value[1]))[1])


def _candidate_models(random_state: int) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2_000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_and_save(
    data_path: Path | str = DEFAULT_DATA,
    model_dir: Path | str = MODEL_DIR,
    processed_dir: Path | str = PROCESSED_DIR,
    random_state: int = 42,
) -> dict:
    """Run model selection, evaluate on an untouched test set, and persist artifacts."""
    model_dir = Path(model_dir)
    processed_dir = Path(processed_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    frame = load_data(data_path)
    X = frame[FEATURES]
    y = (frame["Target"] == "Dropout").astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    validation_results: dict[str, dict] = {}
    fitted_candidates: dict[str, Pipeline] = {}
    for name, candidate in _candidate_models(random_state).items():
        fitted = clone(candidate).fit(X_train, y_train)
        probabilities = fitted.predict_proba(X_validation)[:, 1]
        threshold = _choose_threshold(y_validation, probabilities)
        validation_results[name] = {
            **_metric_dict(y_validation, probabilities, threshold),
            "threshold": threshold,
        }
        fitted_candidates[name] = fitted

    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["f1_dropout"],
            validation_results[name]["recall_dropout"],
        ),
    )
    selected_threshold = validation_results[selected_name]["threshold"]

    X_train_final = pd.concat([X_train, X_validation])
    y_train_final = pd.concat([y_train, y_validation])
    selected_model = clone(_candidate_models(random_state)[selected_name]).fit(
        X_train_final, y_train_final
    )
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_metrics = _metric_dict(y_test, test_probabilities, selected_threshold)

    defaults = {feature: float(X[feature].median()) for feature in FEATURES}
    ranges = {
        feature: {"min": float(X[feature].min()), "max": float(X[feature].max())}
        for feature in FEATURES
    }
    bundle = {
        "pipeline": selected_model,
        "features": FEATURES,
        "threshold": selected_threshold,
        "label": "Dropout",
        "defaults": defaults,
        "ranges": ranges,
    }
    joblib.dump(bundle, model_dir / "dropout_model.joblib")

    dashboard = build_dashboard_data(frame)
    dashboard.to_csv(processed_dir / "student_dashboard.csv", index=False)
    with sqlite3.connect(processed_dir / "student_dashboard.db") as connection:
        dashboard.to_sql("student_performance", connection, if_exists="replace", index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_rows": int(len(frame)),
        "source_features": int(frame.shape[1] - 1),
        "target_distribution": {
            key: int(value) for key, value in frame["Target"].value_counts().items()
        },
        "binary_dropout_rate": float(y.mean()),
        "features": FEATURES,
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_validation)),
            "test": int(len(X_test)),
        },
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "defaults": defaults,
        "ranges": ranges,
        "random_state": random_state,
    }
    (model_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    metadata = train_and_save(data_path=args.data)
    metrics = metadata["test_metrics"]
    print(f"Selected model : {metadata['selected_model']}")
    print(f"Threshold      : {metadata['selected_threshold']:.2f}")
    print(f"Test ROC-AUC   : {metrics['roc_auc']:.3f}")
    print(f"Test recall    : {metrics['recall_dropout']:.3f}")
    print(f"Test F1        : {metrics['f1_dropout']:.3f}")


if __name__ == "__main__":
    main()
