"""Real-time streaming detection pipeline.

The pipeline consumes transactions from a bounded queue, featurizes them with
the streaming feature store, scores them with the trained model, and applies
the decision policy. It reports throughput and latency so the streaming
behaviour is measurable rather than asserted.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from payguard.domain import Decision, RiskScore, RiskTier, Transaction
from payguard.features import FeatureStore
from payguard.policy import Policy, label_for


@dataclass
class PipelineStats:
    """Counters describing what the pipeline has processed."""

    processed: int = 0
    allowed: int = 0
    review: int = 0
    challenged: int = 0
    blocked: int = 0
    total_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def elapsed_seconds(self) -> float:
        return max(1e-9, time.perf_counter() - self.started_at)

    @property
    def throughput_per_second(self) -> float:
        return self.processed / self.elapsed_seconds

    @property
    def mean_latency_ms(self) -> float:
        if self.processed == 0:
            return 0.0
        return self.total_latency_ms / self.processed

    def to_dict(self) -> dict[str, float | int]:
        """Return a JSON-serialisable snapshot of the counters."""
        return {
            "processed": self.processed,
            "allowed": self.allowed,
            "review": self.review,
            "challenged": self.challenged,
            "blocked": self.blocked,
            "throughput_per_second": round(self.throughput_per_second, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "max_latency_ms": round(self.max_latency_ms, 3),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


class TransactionStream:
    """A bounded queue standing in for a broker such as Kafka."""

    def __init__(self, maxsize: int = 10_000) -> None:
        self._queue: queue.Queue[Transaction | None] = queue.Queue(maxsize=maxsize)

    def publish(self, transaction: Transaction) -> None:
        """Add a transaction to the stream."""
        self._queue.put(transaction)

    def consume(self, timeout: float = 1.0) -> Transaction | None:
        """Take the next transaction, returning ``None`` on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Signal the end of the stream."""
        self._queue.put(None)

    def __len__(self) -> int:
        return self._queue.qsize()


class Detector:
    """Scores transactions against a trained model and applies the policy."""

    def __init__(
        self,
        model,
        policy: Policy | None = None,
        feature_store: FeatureStore | None = None,
        feature_names: list[str] | None = None,
        scaler=None,
    ) -> None:
        self.model = model
        self.policy = policy or Policy()
        self.store = feature_store or FeatureStore()
        self.feature_names = feature_names
        self.scaler = scaler
        self.stats = PipelineStats()

    def _prepare(self, features: dict[str, float]) -> list[float]:
        names = self.feature_names or list(features.keys())
        vector = [float(features.get(name, 0.0)) for name in names]
        if self.scaler is not None:
            vector = list(self.scaler.transform([vector])[0])
        return vector

    def score(self, transaction: Transaction) -> RiskScore:
        """Score one transaction and decide what to do with it."""
        start = time.perf_counter()
        features = self.store.featurize(transaction)
        vector = self._prepare(features)
        probability = float(self.model.predict_proba([vector])[0][1])

        tier, decision = self.policy.evaluate(probability)
        reasons = self._explain(features, tier)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        self.stats.processed += 1
        self.stats.total_latency_ms += elapsed_ms
        self.stats.max_latency_ms = max(self.stats.max_latency_ms, elapsed_ms)
        if decision == Decision.ALLOW:
            self.stats.allowed += 1
        elif decision == Decision.ALLOW_WITH_REVIEW:
            self.stats.review += 1
        elif decision == Decision.CHALLENGE:
            self.stats.challenged += 1
        else:
            self.stats.blocked += 1

        return RiskScore(
            transaction_id=transaction.transaction_id,
            fraud_probability=probability,
            risk_tier=tier,
            decision=decision,
            top_reasons=reasons,
        )

    def _explain(self, features: dict[str, float], tier: RiskTier) -> list[str]:
        """Derive human-readable reasons for the risk assessment."""
        reasons: list[str] = []
        if features.get("is_card_testing_amount") and features.get("has_card_bin"):
            reasons.append("Very low-value card transaction, consistent with card testing")
        if features.get("short_window_burst"):
            reasons.append(
                f"Multiple attempts within {features['velocity_short_count']:.0f} in a short window"
            )
        if features.get("country_mismatch") or features.get("is_high_risk_country"):
            reasons.append("Transaction country differs from the customer's usual location")
        if features.get("amount_zscore", 0.0) > 4.0:
            reasons.append(
                f"Amount is {features['amount_zscore']:.1f} standard deviations above this customer's average"
            )
        if features.get("device_known") == 0.0 and features.get("customer_transaction_count", 0.0) > 5:
            reasons.append("Unknown device for an established customer")
        if features.get("is_crypto"):
            reasons.append("Payment instrument carries elevated risk")
        if features.get("merchant_fraud_rate", 0.0) > 0.05:
            reasons.append(
                f"Merchant has an observed fraud rate of {features['merchant_fraud_rate']:.1%}"
            )
        if features.get("distinct_devices_24h", 0.0) > 3:
            reasons.append("Customer used several devices within 24 hours")

        if not reasons:
            reasons.append(label_for(tier))
        return reasons[: max(1, self.policy.require_reason_count)]


class StreamingPipeline:
    """Runs the detector over a stream, optionally on a background thread."""

    def __init__(self, detector: Detector, stream: TransactionStream) -> None:
        self.detector = detector
        self.stream = stream
        self._results: list[RiskScore] = []

    def run(self, max_items: int | None = None) -> list[RiskScore]:
        """Consume the stream until it closes or ``max_items`` is reached."""
        results: list[RiskScore] = []
        while max_items is None or len(results) < max_items:
            transaction = self.stream.consume()
            if transaction is None:
                break
            results.append(self.detector.score(transaction))
        self._results = results
        return results

    def run_in_background(self) -> threading.Thread:
        """Start consuming the stream on a background thread."""
        thread = threading.Thread(target=self.run, daemon=True)
        thread.start()
        return thread

    @property
    def results(self) -> list[RiskScore]:
        """Return the scores produced so far."""
        return list(self._results)


def process_batch(
    detector: Detector, transactions: Iterable[Transaction]
) -> Iterator[RiskScore]:
    """Score an iterable of transactions in order."""
    for transaction in transactions:
        yield detector.score(transaction)
