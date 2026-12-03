"""Tests for the synthetic transaction generator."""

from __future__ import annotations

from collections import Counter

from payguard.simulator import FRAUD_PATTERNS, generate_burst_stream, generate_stream


def test_stream_is_reproducible() -> None:
    """Two generations with the same seed produce identical data."""
    first = list(generate_stream(n_transactions=200, seed=42))
    second = list(generate_stream(n_transactions=200, seed=42))
    assert [t.transaction_id for t in first] == [t.transaction_id for t in second]
    assert [t.amount for t in first] == [t.amount for t in second]


def test_stream_contains_both_classes() -> None:
    """The generated stream mixes legitimate and fraudulent traffic."""
    transactions = list(generate_stream(n_transactions=3000, seed=7))
    labels = [t.is_fraud for t in transactions]
    assert any(labels), "expected some fraudulent transactions"
    assert not all(labels), "expected some legitimate transactions"


def test_fraud_rate_is_close_to_target() -> None:
    """The realised fraud rate is near the requested rate."""
    transactions = list(generate_stream(n_transactions=8000, seed=11, fraud_rate=0.08))
    rate = sum(t.is_fraud for t in transactions) / len(transactions)
    assert 0.06 < rate < 0.10


def test_every_fraud_pattern_is_represented() -> None:
    """All fraud patterns appear in a sufficiently large stream."""
    transactions = list(generate_stream(n_transactions=20_000, seed=3))
    observed = {t.fraud_type for t in transactions if t.is_fraud}
    assert observed <= set(FRAUD_PATTERNS)
    assert len(observed) >= 5


def test_fraudulent_transactions_carry_a_type() -> None:
    """Labelled fraud always records the pattern that produced it."""
    transactions = list(generate_stream(n_transactions=3000, seed=5))
    for transaction in transactions:
        if transaction.is_fraud:
            assert transaction.fraud_type in FRAUD_PATTERNS
        else:
            assert transaction.fraud_type is None


def test_card_testing_uses_tiny_amounts() -> None:
    """Card testing transactions are low value."""
    transactions = list(generate_stream(n_transactions=20_000, seed=13))
    testing = [t for t in transactions if t.fraud_type == "card_testing"]
    assert testing
    assert all(t.amount <= 5.0 for t in testing)


def test_high_risk_countries_appear_in_fraud() -> None:
    """Geography-based fraud targets higher-risk jurisdictions."""
    transactions = list(generate_stream(n_transactions=20_000, seed=17))
    geo = [t for t in transactions if t.fraud_type in ("geo_mismatch", "account_takeover")]
    assert geo
    assert any(t.country_code in ("NG", "RU", "VE", "UA", "RO") for t in geo)


def test_burst_stream_is_time_clustered() -> None:
    """A velocity burst arrives within a few seconds."""
    burst = generate_burst_stream("CUST-00001", n_transactions=8, seed=3)
    assert len(burst) == 8
    span = (burst[-1].timestamp - burst[0].timestamp).total_seconds()
    assert span <= 30
    assert all(t.fraud_type == "velocity_burst" for t in burst)


def test_transaction_ids_are_unique() -> None:
    """Every transaction in the stream has a distinct identifier."""
    transactions = list(generate_stream(n_transactions=5000, seed=19))
    ids = [t.transaction_id for t in transactions]
    assert len(set(ids)) == len(ids)


def test_pattern_distribution_is_not_degenerate() -> None:
    """No single fraud pattern dominates the stream."""
    transactions = list(generate_stream(n_transactions=20_000, seed=23))
    counts = Counter(t.fraud_type for t in transactions if t.is_fraud)
    top = counts.most_common(1)[0]
    assert top[1] / sum(counts.values()) < 0.5
