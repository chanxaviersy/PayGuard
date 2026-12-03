"""Shared pytest fixtures for the PayGuard test suite."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from payguard.domain import PaymentMethod, Transaction
from payguard.features import FEATURE_NAMES, FeatureStore
from payguard.pipeline import Detector
from payguard.policy import Policy
from payguard.simulator import generate_burst_stream, generate_stream


@pytest.fixture(autouse=True)
def _reset_module_detector():
    """Clear the module-level detector so tests do not leak state."""
    from payguard.api import set_detector

    set_detector(None)
    yield
    set_detector(None)


@pytest.fixture(scope="session")
def transactions() -> list[Transaction]:
    """A small deterministic transaction stream for training."""
    return list(generate_stream(n_transactions=6000, seed=1234))


@pytest.fixture(scope="session")
def trained_model(transactions: list[Transaction]):
    """A model fitted on the small stream, shared across tests."""
    from payguard.features import featurize_transactions, to_matrix

    rows, labels = featurize_transactions(transactions)
    matrix = np.asarray(to_matrix(rows), dtype=float)
    target = np.asarray(labels, dtype=int)

    model = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.1, max_depth=4, random_state=7
    )
    model.fit(matrix, target)
    return model


@pytest.fixture
def detector(trained_model) -> Detector:
    """A detector wired to the shared model."""
    return Detector(
        model=trained_model,
        policy=Policy(),
        feature_store=FeatureStore(),
        feature_names=list(FEATURE_NAMES),
    )


@pytest.fixture
def burst_transactions() -> list[Transaction]:
    """A rapid burst of transactions for one customer."""
    return generate_burst_stream("CUST-00001", n_transactions=10, seed=99)


def make_transaction(
    transaction_id: str = "TX-TEST-0001",
    customer_id: str = "CUST-00001",
    amount: float = 100.0,
    country_code: str = "HK",
    device_id: str = "DEV-00001-0",
    hour: int = 12,
    is_fraud: bool = False,
    fraud_type: str | None = None,
) -> Transaction:
    """Build a transaction with sensible defaults for tests."""
    from datetime import datetime, timezone

    return Transaction(
        transaction_id=transaction_id,
        customer_id=customer_id,
        merchant_id="MERCH-0001",
        amount=amount,
        currency="HKD",
        timestamp=datetime(2024, 6, 1, hour, 30, tzinfo=timezone.utc),
        payment_method=PaymentMethod.CARD,
        ip_address="203.198.45.10",
        device_id=device_id,
        country_code=country_code,
        card_bin="453201" if is_fraud else None,
        is_fraud=is_fraud,
        fraud_type=fraud_type,
    )
