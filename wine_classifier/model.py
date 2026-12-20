"""Data loading, training, evaluation and inference for the wine quality classifier."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_MODEL_PATH = Path("models/wine_model.joblib")
WINE_TYPES = ("red", "white")
CHEMICAL_FEATURES = (
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
)
FEATURES = (*CHEMICAL_FEATURES, "is_red")
GOOD_QUALITY = 7  # quality score (0-10) from which a wine counts as "good"
LABELS = ("not good", "good")
RANDOM_STATE = 42


@dataclass
class TrainResult:
    model: RandomForestClassifier
    cv_roc_auc: np.ndarray
    test_roc_auc: float
    test_f1: float
    report: str
    confusion: np.ndarray


def load_data(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return features X (chemical features + is_red) and quality scores for both wine types.

    Exact duplicate rows are dropped so that the same wine cannot land in both train and test.
    """
    rows = []
    for wine_type in WINE_TYPES:
        with open(data_dir / f"winequality-{wine_type}.csv", newline="") as f:
            reader = csv.reader(f, delimiter=";")
            header = next(reader)
            if tuple(header[:-1]) != CHEMICAL_FEATURES or header[-1] != "quality":
                raise ValueError(f"Unexpected columns in winequality-{wine_type}.csv: {header}")
            is_red = 1.0 if wine_type == "red" else 0.0
            rows.extend([*map(float, r[:-1]), is_red, float(r[-1])] for r in reader)

    data = np.unique(np.array(rows), axis=0)
    return data[:, :-1], data[:, -1].astype(int)


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )


def train(test_size: float = 0.2, data_dir: Path = DATA_DIR) -> TrainResult:
    """Fit on a stratified train split and evaluate on the held-out test split."""
    X, quality = load_data(data_dir)
    y = (quality >= GOOD_QUALITY).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    model = build_model()
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    return TrainResult(
        model=model,
        cv_roc_auc=cv_roc_auc,
        test_roc_auc=roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        test_f1=f1_score(y_test, y_pred),
        report=classification_report(y_test, y_pred, target_names=LABELS),
        confusion=confusion_matrix(y_test, y_pred),
    )


def save(model: RandomForestClassifier, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> RandomForestClassifier:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m wine_classifier train` first.")
    return joblib.load(path)


def predict(model: RandomForestClassifier, wine_type: str, measurements: list[float]) -> tuple[str, float]:
    """Return the predicted label and the probability that one wine is good."""
    if wine_type not in WINE_TYPES:
        raise ValueError(f"Wine type must be one of {WINE_TYPES}, got {wine_type!r}")
    if len(measurements) != len(CHEMICAL_FEATURES):
        raise ValueError(f"Expected {len(CHEMICAL_FEATURES)} measurements, got {len(measurements)}")
    if any(not np.isfinite(v) or v < 0 for v in measurements):
        raise ValueError("Measurements must be non-negative numbers")

    x = np.array([[*measurements, 1.0 if wine_type == "red" else 0.0]])
    p_good = float(model.predict_proba(x)[0, 1])
    return LABELS[int(model.predict(x)[0])], p_good
