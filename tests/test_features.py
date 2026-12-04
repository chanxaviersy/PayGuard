"""Tests for feature engineering and the streaming feature store."""

from __future__ import annotations

from payguard.features import (
    FEATURE_NAMES,
    SHORT_WINDOW_MINUTES,
    FeatureStore,
    featurize_transactions,
    to_matrix,
)
from payguard.simulator import generate_burst_stream, generate_stream
from tests.conftest import make_transaction


def test_feature_vector_has_expected_shape() -> None:
    """Featurizing one transaction yields every declared feature."""
    store = FeatureStore()
    features = store.featurize(make_transaction())
    assert set(FEATURE_NAMES) == set(features.keys())
    assert len(to_matrix([features])) == 1
    assert len(to_matrix([features])[0]) == len(FEATURE_NAMES)


def test_features_are_finite() -> None:
    """No feature contains NaN or infinity."""
    transactions = list(generate_stream(n_transactions=500, seed=2))
    rows, _ = featurize_transactions(transactions)
    for row in rows:
        for name, value in row.items():
            assert value == value, f"{name} is NaN"
            assert abs(value) < 1e12, f"{name} is out of range"


def test_amount_deviation_is_computed_against_history() -> None:
    """A large amount produces a positive z-score once history exists."""
    store = FeatureStore()
    for index in range(8):
        store.featurize(make_transaction(transaction_id=f"TX-{index}", amount=50.0))
    features = store.featurize(make_transaction(transaction_id="TX-big", amount=5000.0))
    assert features["amount_zscore"] > 3.0
    assert features["amount_ratio_to_mean"] > 5.0


def test_velocity_count_increases_within_window() -> None:
    """Rapid transactions raise the short-window velocity count."""
    store = FeatureStore()
    burst = generate_burst_stream("CUST-00001", n_transactions=5, seed=2)
    counts = []
    for transaction in burst:
        features = store.featurize(transaction)
        counts.append(features["velocity_short_count"])
    assert counts[-1] >= 4
    assert features["short_window_burst"] == 1.0


def test_unknown_device_is_flagged() -> None:
    """A device the customer has never used is marked unknown."""
    store = FeatureStore()
    store.featurize(make_transaction(device_id="DEV-KNOWN"))
    features = store.featurize(make_transaction(device_id="DEV-NEW"))
    assert features["device_known"] == 0.0


def test_known_device_is_recognised() -> None:
    """A previously seen device is marked as known."""
    store = FeatureStore()
    store.featurize(make_transaction(device_id="DEV-KNOWN"))
    features = store.featurize(make_transaction(device_id="DEV-KNOWN"))
    assert features["device_known"] == 1.0


def test_high_risk_country_is_flagged() -> None:
    """Transactions from high-risk jurisdictions raise the country risk."""
    store = FeatureStore()
    features = store.featurize(make_transaction(country_code="NG"))
    assert features["is_high_risk_country"] == 1.0
    assert features["country_risk"] >= 0.7


def test_low_value_card_transaction_is_marked() -> None:
    """Tiny card payments are flagged as card-testing candidates."""
    store = FeatureStore()
    features = store.featurize(make_transaction(amount=2.5, is_fraud=True))
    assert features["is_card_testing_amount"] == 1.0
    assert features["has_card_bin"] == 1.0


def test_crypto_payment_carries_elevated_risk() -> None:
    """Crypto payments score higher on the payment-method risk feature."""
    from dataclasses import replace

    from payguard.domain import PaymentMethod

    store = FeatureStore()
    crypto = replace(make_transaction(), payment_method=PaymentMethod.CRYPTO)
    crypto_features = store.featurize(crypto)
    card_features = store.featurize(make_transaction(transaction_id="TX-card"))
    assert crypto_features["payment_method_risk"] > card_features["payment_method_risk"]
    assert crypto_features["is_crypto"] == 1.0


def test_merchant_risk_reflects_observed_outcomes() -> None:
    """A merchant with observed fraud receives a higher risk score."""
    store = FeatureStore()
    for _ in range(10):
        store.observe_outcome("MERCH-BAD", is_fraud=True)
    for _ in range(10):
        store.observe_outcome("MERCH-GOOD", is_fraud=False)
    assert store.merchant_risk("MERCH-BAD") > store.merchant_risk("MERCH-GOOD")


def test_short_window_is_shorter_than_long_window() -> None:
    """Window sizes are ordered as configured."""
    assert SHORT_WINDOW_MINUTES < 60 < 24 * 60


def test_featurize_returns_labels_matching_transactions() -> None:
    """Labels returned alongside features match the transaction labels."""
    transactions = list(generate_stream(n_transactions=200, seed=9))
    rows, labels = featurize_transactions(transactions)
    assert len(rows) == len(labels) == len(transactions)
    assert sum(labels) == sum(t.is_fraud for t in transactions)


def test_binary_features_are_left_unscaled() -> None:
    """Indicators pass through the scaler unchanged.

    A binary indicator has no units to standardize, and rescaling one
    that fires rarely produces values of dozens of standard
    deviations, which overflows the arithmetic inside scikit-learn's
    solver.
    """
    import numpy as np

    from payguard.features import BINARY_FEATURES, BinaryAwareScaler

    scaler = BinaryAwareScaler(list(FEATURE_NAMES))

    matrix = np.zeros((200, len(FEATURE_NAMES)), dtype=float)
    matrix[:, 0] = np.linspace(10.0, 2000.0, 200)
    mismatch_index = FEATURE_NAMES.index("country_mismatch")
    matrix[:4, mismatch_index] = 1.0

    scaled = scaler.fit_transform(matrix)

    assert set(np.unique(scaled[:, mismatch_index])) <= {0.0, 1.0}
    assert scaled[:, mismatch_index].max() <= 1.0

    # The continuous features are scaled, so they are centred.
    amount_index = FEATURE_NAMES.index("amount")
    assert abs(float(scaled[:, amount_index].mean())) < 1e-9


def test_scaler_round_trips_continuous_features() -> None:
    """Scaling and unscaling returns the original continuous values."""
    import numpy as np

    from payguard.features import BinaryAwareScaler

    scaler = BinaryAwareScaler(list(FEATURE_NAMES))

    matrix = np.zeros((50, len(FEATURE_NAMES)), dtype=float)
    matrix[:, 0] = np.linspace(10.0, 500.0, 50)
    matrix[:, 2] = np.linspace(-3.0, 3.0, 50)

    restored = scaler.inverse_transform(scaler.fit_transform(matrix))

    for name in ("amount", "amount_zscore"):
        index = FEATURE_NAMES.index(name)
        assert np.allclose(restored[:, index], matrix[:, index])


def test_scaler_rejects_a_mismatched_matrix() -> None:
    """A matrix with the wrong number of features is refused."""
    import numpy as np

    from payguard.features import BinaryAwareScaler

    scaler = BinaryAwareScaler(list(FEATURE_NAMES))
    scaler.fit(np.zeros((10, len(FEATURE_NAMES))))

    try:
        scaler.transform(np.zeros((10, len(FEATURE_NAMES) + 1)))
    except ValueError:
        return
    raise AssertionError("a mismatched matrix should be refused")


def test_declared_binary_features_are_all_indicators() -> None:
    """Every feature named as binary really only ever takes 0 or 1."""
    import numpy as np

    from payguard.features import BINARY_FEATURES

    transactions = list(generate_stream(n_transactions=600, seed=11))
    rows, _ = featurize_transactions(transactions)

    for name in BINARY_FEATURES:
        assert name in FEATURE_NAMES, f"{name} is not a declared feature"
        values = {row[name] for row in rows}
        assert values <= {0.0, 1.0}, f"{name} took the value {values}"
