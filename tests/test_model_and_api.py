"""End-to-end tests for model training, evaluation, and the HTTP API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from payguard.features import FEATURE_NAMES, FeatureStore, featurize_transactions, to_matrix
from payguard.model import build_baseline, build_pipeline, evaluate, feature_importance
from payguard.pipeline import Detector
from payguard.policy import Policy
from payguard.server import create_app


def test_pipeline_model_detects_fraud(transactions) -> None:
    """The trained detector separates fraud from legitimate traffic."""
    rows, labels = featurize_transactions(transactions)
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    split = int(len(matrix) * 0.8)
    x_train, x_test = matrix[:split], matrix[split:]
    y_train, y_test = target[:split], target[split:]

    model = build_pipeline(use_calibration=False)
    model.fit(x_train, y_train)
    report = evaluate(model, x_test, y_test)

    assert report.roc_auc > 0.85
    assert report.f1 > 0.5
    assert report.recall > 0.4
    assert report.n_test == len(y_test)


def test_baseline_is_weaker_than_the_boosted_model(transactions) -> None:
    """The gradient boosting model outperforms a linear baseline."""
    rows, labels = featurize_transactions(transactions)
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    split = int(len(matrix) * 0.8)
    x_train, x_test = matrix[:split], matrix[split:]
    y_train, y_test = target[:split], target[split:]

    from payguard.features import BinaryAwareScaler

    scaler = BinaryAwareScaler(list(FEATURE_NAMES))
    scaled_train = scaler.fit_transform(x_train)
    # The baseline is fitted on scaled features, so it has to be scored
    # on scaled features too. Evaluating it on the raw test matrix
    # feeds the model values that are thousands of times larger than
    # anything it was fitted on, which overflows inside scikit-learn
    # and produces a baseline that looks worse than chance.
    scaled_test = scaler.transform(x_test)

    boosted = build_pipeline(use_calibration=False)
    boosted.fit(x_train, y_train)
    boosted_report = evaluate(boosted, x_test, y_test)

    baseline = build_baseline()
    baseline.fit(scaled_train, y_train)
    baseline_report = evaluate(baseline, scaled_test, y_test)

    # The comparison only means something if the baseline is actually
    # a working model, so it is checked for that first.
    assert baseline_report.roc_auc > 0.5, (
        "the baseline should be a working classifier, not a broken one"
    )
    assert boosted_report.roc_auc > baseline_report.roc_auc


def test_evaluation_report_captures_the_confusion_matrix(transactions) -> None:
    """The confusion matrix counts sum to the number of test samples."""
    rows, labels = featurize_transactions(transactions)
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    model = build_pipeline(use_calibration=False)
    model.fit(matrix[:2000], target[:2000])
    report = evaluate(model, matrix[2000:], target[2000:])

    total = sum(report.confusion.values())
    assert total == report.n_test
    assert report.confusion["true_positive"] + report.confusion["false_negative"] == sum(
        target[2000:]
    )


def test_feature_importance_is_ranked() -> None:
    """Feature importance is returned in descending order."""
    from payguard.simulator import generate_stream

    rows, labels = featurize_transactions(
        list(generate_stream(n_transactions=3000, seed=31))
    )
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    split = int(len(matrix) * 0.8)
    x_train, x_test = matrix[:split], matrix[split:]
    y_train, y_test = target[:split], target[split:]

    model = build_pipeline(use_calibration=False)
    model.fit(x_train, y_train)
    importance = feature_importance(model, list(FEATURE_NAMES), x_test, y_test)

    assert len(importance) == len(FEATURE_NAMES)
    weights = [weight for _, weight in importance]
    assert weights == sorted(weights, reverse=True)
    assert sum(weights) == pytest.approx(1.0, abs=1e-6)
    assert weights[0] > 0.0


def test_permutation_importance_identifies_a_planted_signal() -> None:
    """Permutation importance surfaces a feature the model relies on."""
    from payguard.simulator import generate_stream

    rows, labels = featurize_transactions(
        list(generate_stream(n_transactions=4000, seed=37))
    )
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    split = int(len(matrix) * 0.8)
    x_train, x_test = matrix[:split], matrix[split:]
    y_train, y_test = target[:split], target[split:]

    model = build_pipeline(use_calibration=False)
    model.fit(x_train, y_train)
    importance = dict(feature_importance(model, list(FEATURE_NAMES), x_test, y_test))

    top_features = set(
        name for name, _ in sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:8]
    )
    assert top_features & {
        "amount",
        "amount_zscore",
        "amount_ratio_to_mean",
        "is_card_testing_amount",
        "country_risk",
        "short_window_burst",
        "velocity_short_count",
        "is_high_risk_country",
    }


@pytest.fixture
def isolated_app():
    """Build an app that never loads artefacts from disk.

    Tests install their own detector, so the lifespan hook must not replace it
    with a model saved by a previous training run.
    """
    from payguard.server import create_app

    return create_app(artifact_dir="")


def test_api_scores_a_transaction(detector: Detector, isolated_app) -> None:
    """The scoring endpoint returns a decision for a submitted payment."""
    from payguard.api import set_detector

    set_detector(detector)
    with TestClient(isolated_app) as client:
        response = client.post(
            "/api/v1/score",
            json={
                "transaction_id": "TX-API-1",
                "customer_id": "CUST-00001",
                "merchant_id": "MERCH-0001",
                "amount": 240.0,
                "country_code": "HK",
                "device_id": "DEV-00001-0",
                "ip_address": "203.198.45.10",
                "payment_method": "card",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["transaction_id"] == "TX-API-1"
        assert 0.0 <= payload["fraud_probability"] <= 1.0
        assert payload["decision"] in ("allow", "allow_with_review", "challenge", "block")


def test_api_reports_health_without_a_model() -> None:
    """The health endpoint reports when no model has been loaded."""
    app = create_app(artifact_dir="")
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_api_exposes_the_policy(detector: Detector, isolated_app) -> None:
    """The policy endpoint returns the active thresholds."""
    from payguard.api import set_detector

    set_detector(detector)
    with TestClient(isolated_app) as client:
        response = client.get("/api/v1/policy")
        assert response.status_code == 200
        payload = response.json()
        assert payload["block_threshold"] == Policy().block_threshold
        assert payload["challenge_threshold"] < payload["block_threshold"]
        assert payload["review_threshold"] < payload["challenge_threshold"]


def test_api_tracks_statistics(detector: Detector, isolated_app) -> None:
    """Scoring through the API updates the pipeline counters."""
    from payguard.api import set_detector

    set_detector(detector)
    with TestClient(isolated_app) as client:
        for index in range(3):
            client.post(
                "/api/v1/score",
                json={
                    "transaction_id": f"TX-API-{index}",
                    "customer_id": "CUST-00001",
                    "merchant_id": "MERCH-0001",
                    "amount": 100.0,
                },
            )
        stats = client.get("/api/v1/stats").json()
        assert stats["processed"] == 3


def test_api_validates_the_amount(detector: Detector, isolated_app) -> None:
    """A non-positive amount is rejected by validation."""
    from payguard.api import set_detector

    set_detector(detector)
    with TestClient(isolated_app) as client:
        response = client.post(
            "/api/v1/score",
            json={
                "transaction_id": "TX-BAD",
                "customer_id": "CUST-00001",
                "merchant_id": "MERCH-0001",
                "amount": -5.0,
            },
        )
        assert response.status_code == 422


def test_api_returns_503_when_no_model_is_loaded(isolated_app) -> None:
    """Scoring without a loaded model reports that the service is unavailable."""
    from payguard.api import set_detector

    set_detector(None)
    with TestClient(isolated_app) as client:
        response = client.post(
            "/api/v1/score",
            json={
                "transaction_id": "TX-NOMODEL",
                "customer_id": "CUST-00001",
                "merchant_id": "MERCH-0001",
                "amount": 50.0,
            },
        )
        assert response.status_code == 503


_ = FeatureStore
