"""Tests for the streaming detection pipeline."""

from __future__ import annotations

from payguard.domain import Decision, RiskTier
from payguard.pipeline import Detector, StreamingPipeline, TransactionStream
from payguard.simulator import generate_stream
from tests.conftest import make_transaction


def test_scoring_produces_a_valid_outcome(detector: Detector) -> None:
    """Scoring a transaction returns a probability, tier, and decision."""
    result = detector.score(make_transaction())
    assert 0.0 <= result.fraud_probability <= 1.0
    assert result.risk_tier in list(RiskTier)
    assert result.decision in list(Decision)
    assert result.top_reasons


def test_stats_are_counted(detector: Detector) -> None:
    """Pipeline statistics reflect the transactions processed."""
    for index in range(5):
        detector.score(make_transaction(transaction_id=f"TX-{index}"))
    stats = detector.stats.to_dict()
    assert stats["processed"] == 5
    assert (
        stats["allowed"]
        + stats["review"]
        + stats["challenged"]
        + stats["blocked"]
        == 5
    )


def test_latency_is_measured(detector: Detector) -> None:
    """Per-transaction latency is recorded."""
    detector.score(make_transaction())
    assert detector.stats.mean_latency_ms >= 0.0
    assert detector.stats.max_latency_ms >= 0.0


def test_fraud_scores_higher_than_legitimate(detector: Detector) -> None:
    """A blatant fraud pattern outscores ordinary traffic."""
    detector.score(make_transaction(transaction_id="TX-ok", amount=80.0))
    suspicious = detector.score(
        make_transaction(
            transaction_id="TX-bad",
            amount=4900.0,
            country_code="NG",
            device_id="DEV-UNKNOWN-1",
            is_fraud=True,
            fraud_type="account_takeover",
        )
    )
    assert suspicious.fraud_probability > 0.5
    assert suspicious.decision in (Decision.CHALLENGE, Decision.BLOCK)


def test_reasons_describe_the_risk(detector: Detector) -> None:
    """Risk reasons mention the signals that triggered the assessment."""
    detector.score(make_transaction(transaction_id="TX-1"))
    result = detector.score(
        make_transaction(
            transaction_id="TX-2",
            amount=5000.0,
            country_code="NG",
            device_id="DEV-UNKNOWN-2",
            is_fraud=True,
        )
    )
    joined = " ".join(result.top_reasons).lower()
    assert any(
        keyword in joined
        for keyword in ("standard deviations", "country", "device", "merchant")
    )


def test_stream_publishes_and_consumes() -> None:
    """The broker abstraction delivers published transactions in order."""
    stream = TransactionStream()
    first = make_transaction(transaction_id="TX-1")
    second = make_transaction(transaction_id="TX-2")
    stream.publish(first)
    stream.publish(second)
    assert stream.consume().transaction_id == "TX-1"
    assert stream.consume().transaction_id == "TX-2"


def test_pipeline_processes_a_stream(detector: Detector) -> None:
    """The pipeline scores every transaction published to the stream."""
    stream = TransactionStream()
    for index in range(10):
        stream.publish(make_transaction(transaction_id=f"TX-{index}"))
    results = StreamingPipeline(detector, stream).run()
    assert len(results) == 10
    assert detector.stats.processed == 10


def test_pipeline_stops_when_the_stream_closes(detector: Detector) -> None:
    """Closing the stream ends the pipeline cleanly."""
    stream = TransactionStream()
    stream.publish(make_transaction(transaction_id="TX-1"))
    stream.close()
    results = StreamingPipeline(detector, stream).run()
    assert len(results) == 1


def test_pipeline_sustains_realistic_throughput(detector: Detector) -> None:
    """Scoring throughput is high enough for real-time use."""
    transactions = list(generate_stream(n_transactions=1500, seed=21))
    stream = TransactionStream()
    for transaction in transactions:
        stream.publish(transaction)
    pipeline = StreamingPipeline(detector, stream)
    pipeline.run()
    assert detector.stats.throughput_per_second > 50


def test_risk_score_requires_action_flag() -> None:
    """A blocked score is flagged as needing intervention."""
    from payguard.domain import RiskScore

    score = RiskScore(
        transaction_id="TX-1",
        fraud_probability=0.99,
        risk_tier=RiskTier.CRITICAL,
        decision=Decision.BLOCK,
    )
    assert score.requires_action

    allowed = RiskScore(
        transaction_id="TX-2",
        fraud_probability=0.01,
        risk_tier=RiskTier.LOW,
        decision=Decision.ALLOW,
    )
    assert not allowed.requires_action
