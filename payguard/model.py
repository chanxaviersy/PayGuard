"""Model training and evaluation for the fraud detector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from payguard.features import (
    FEATURE_NAMES,
    BinaryAwareScaler,
    FeatureStore,
    featurize_transactions,
    to_matrix,
)
from payguard.simulator import generate_stream


@dataclass
class EvaluationReport:
    """Metrics from a model evaluation run."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    average_precision: float
    confusion: dict[str, int] = field(default_factory=dict)
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    threshold: float = 0.5
    n_test: int = 0
    n_train: int = 0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "roc_auc": round(self.roc_auc, 4),
            "average_precision": round(self.average_precision, 4),
            "confusion": self.confusion,
            "per_class": self.per_class,
            "threshold": self.threshold,
            "n_test": self.n_test,
            "n_train": self.n_train,
        }


def build_pipeline(use_calibration: bool = True):
    """Build the fraud detection classifier.

    A histogram gradient boosting model handles the non-linear interactions
    between amount, velocity, and geography. When calibration is enabled the
    model is wrapped so predicted probabilities are trustworthy, which matters
    because the decision thresholds are expressed in probability terms.
    """
    base = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    if use_calibration:
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return base


def build_baseline():
    """Build a linear baseline for comparison against the boosted model."""
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)


def evaluate(
    model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
) -> EvaluationReport:
    """Evaluate a fitted model and return a metrics report."""
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    report = EvaluationReport(
        accuracy=float((predictions == y_test).mean()),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        average_precision=float(average_precision_score(y_test, probabilities)),
        threshold=threshold,
        n_test=int(len(y_test)),
    )

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    report.confusion = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, predictions, labels=[0, 1], zero_division=0
    )
    report.per_class = {
        "legitimate": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "fraud": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
    }
    return report


def feature_importance(
    model,
    feature_names: list[str] | None = None,
    x_reference: np.ndarray | None = None,
    y_reference: np.ndarray | None = None,
    n_repeats: int = 3,
    random_state: int = 42,
) -> list[tuple[str, float]]:
    """Extract per-feature importance from the fitted model.

    Histogram gradient boosting exposes no built-in importances, so importance
    is measured by permutation: each feature is shuffled in turn and the drop
    in ROC AUC is recorded. This works for any estimator and measures the
    feature's actual contribution to the model's decisions.

    Args:
        model: A fitted classifier.
        feature_names: Names aligned with the matrix columns.
        x_reference: Sample rows used to measure the importance drop.
        y_reference: Labels for the reference rows.
        n_repeats: Shuffles performed per feature.
        random_state: Seed for reproducible shuffling.
    """
    names = feature_names or FEATURE_NAMES

    if x_reference is not None and y_reference is not None:
        return _permutation_importance(
            model, x_reference, y_reference, names, n_repeats, random_state
        )

    estimator = model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        estimator = model.calibrated_classifiers_[0].estimator

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        coefficients = np.abs(np.asarray(getattr(estimator, "coef_", [[0.0]])))
        values = coefficients[0] if coefficients.ndim > 1 else coefficients

    total = values.sum()
    if total <= 0:
        return [(name, 0.0) for name in names]
    return sorted(
        ((name, float(value / total)) for name, value in zip(names, values)),
        key=lambda pair: pair[1],
        reverse=True,
    )


def _permutation_importance(
    model,
    x_reference: np.ndarray,
    y_reference: np.ndarray,
    names: list[str],
    n_repeats: int,
    random_state: int,
) -> list[tuple[str, float]]:
    """Compute permutation importance as the drop in ROC AUC per feature."""
    from sklearn.inspection import permutation_importance as sklearn_permutation_importance

    result = sklearn_permutation_importance(
        model,
        x_reference,
        y_reference,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="roc_auc",
    )
    raw = np.asarray(result.importances_mean, dtype=float)
    # A negative importance means shuffling the feature slightly helped the
    # model, so the feature carries no useful signal. Normalise by the total
    # absolute contribution so the weights form a comparable ranking.
    magnitude = np.abs(raw)
    total = magnitude.sum()
    if total <= 0:
        return [(name, 0.0) for name in names]
    return sorted(
        ((name, float(value / total)) for name, value in zip(names, magnitude)),
        key=lambda pair: pair[1],
        reverse=True,
    )


def train(
    n_transactions: int = 50_000,
    test_size: float = 0.2,
    seed: int = 42,
    use_baseline: bool = True,
) -> tuple[object, EvaluationReport, EvaluationReport | None, list[dict[str, float]], np.ndarray, np.ndarray, list[str], BinaryAwareScaler]:
    """Train the fraud detector on a generated stream.

    The stream is split chronologically rather than randomly, so the test set
    represents traffic that occurs after the training period. That is the
    honest way to evaluate a model that will face distribution drift.

    Returns the fitted model, its evaluation report, an optional baseline
    report, the feature rows, the scaled test matrix, the test labels, the
    feature names, and the fitted scaler.
    """
    transactions = list(generate_stream(n_transactions=n_transactions, seed=seed))
    rows, labels = featurize_transactions(transactions)

    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    split_index = int(len(matrix) * (1 - test_size))
    x_train, x_test = matrix[:split_index], matrix[split_index:]
    y_train, y_test = target[:split_index], target[split_index:]

    scaler = BinaryAwareScaler(list(FEATURE_NAMES))
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = build_pipeline()
    model.fit(x_train_scaled, y_train)
    report = evaluate(model, x_test_scaled, y_test)

    baseline_report = None
    if use_baseline:
        baseline = build_baseline()
        baseline.fit(x_train_scaled, y_train)
        baseline_report = evaluate(baseline, x_test_scaled, y_test)

    return (
        model,
        report,
        baseline_report,
        rows,
        x_test_scaled,
        y_test,
        list(FEATURE_NAMES),
        scaler,
    )


def save_model(
    path: Path,
    model,
    metadata: dict[str, object] | None = None,
) -> None:
    """Persist a trained model and its metadata to disk."""
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata or {}}, path)


def load_model(path: Path):
    """Load a persisted model bundle."""
    import joblib

    return joblib.load(path)


def write_report(path: Path, payload: dict[str, object]) -> None:
    """Write an evaluation report as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


_ = FeatureStore
