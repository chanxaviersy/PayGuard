"""FastAPI service exposing real-time fraud scoring."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from payguard.domain import Decision, PaymentMethod, RiskTier, Transaction
from payguard.pipeline import Detector, PipelineStats
from payguard.policy import Policy

MODEL_PATH = Path("artifacts/model.joblib")

router = APIRouter(tags=["scoring"])

_detector: Detector | None = None


class TransactionInput(BaseModel):
    """A payment attempt submitted for scoring."""

    transaction_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    merchant_id: str = Field(min_length=1, max_length=64)
    amount: float = Field(gt=0)
    currency: str = Field(default="HKD", max_length=8)
    timestamp: str = Field(default="")
    payment_method: PaymentMethod = PaymentMethod.CARD
    ip_address: str = Field(default="0.0.0.0", max_length=64)
    device_id: str = Field(default="", max_length=64)
    country_code: str = Field(default="HK", max_length=4)
    card_bin: str | None = None


class RiskScoreResponse(BaseModel):
    """The scoring outcome returned to a caller."""

    transaction_id: str
    fraud_probability: float
    risk_tier: RiskTier
    decision: Decision
    top_reasons: list[str]
    requires_action: bool


class PolicyResponse(BaseModel):
    """The active decision thresholds."""

    block_threshold: float
    challenge_threshold: float
    review_threshold: float
    require_reason_count: int


class StatsResponse(BaseModel):
    """Pipeline counters."""

    processed: int
    allowed: int
    review: int
    challenged: int
    blocked: int
    throughput_per_second: float
    mean_latency_ms: float
    max_latency_ms: float


def get_detector() -> Detector:
    """Return the loaded detector, loading the model on first use."""
    global _detector
    if _detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run `python -m payguard.train` first.",
        )
    return _detector


def set_detector(detector: Detector) -> None:
    """Install a detector instance (used by the application factory and tests)."""
    global _detector
    _detector = detector


@router.post("/score", response_model=RiskScoreResponse)
def score_transaction(
    payload: TransactionInput, detector: Detector = Depends(get_detector)
) -> RiskScoreResponse:
    """Score a single transaction and return the decision."""
    from datetime import datetime, timezone

    timestamp = (
        datetime.fromisoformat(payload.timestamp)
        if payload.timestamp
        else datetime.now(timezone.utc)
    )
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)

    transaction = Transaction(
        transaction_id=payload.transaction_id,
        customer_id=payload.customer_id,
        merchant_id=payload.merchant_id,
        amount=payload.amount,
        currency=payload.currency,
        timestamp=timestamp,
        payment_method=payload.payment_method,
        ip_address=payload.ip_address,
        device_id=payload.device_id,
        country_code=payload.country_code,
        card_bin=payload.card_bin,
    )
    result = detector.score(transaction)
    return RiskScoreResponse(
        transaction_id=result.transaction_id,
        fraud_probability=round(result.fraud_probability, 6),
        risk_tier=result.risk_tier,
        decision=result.decision,
        top_reasons=result.top_reasons,
        requires_action=result.requires_action,
    )


@router.get("/policy", response_model=PolicyResponse)
def read_policy(detector: Detector = Depends(get_detector)) -> PolicyResponse:
    """Return the active decision thresholds."""
    policy = detector.policy
    return PolicyResponse(
        block_threshold=policy.block_threshold,
        challenge_threshold=policy.challenge_threshold,
        review_threshold=policy.review_threshold,
        require_reason_count=policy.require_reason_count,
    )


@router.get("/stats", response_model=StatsResponse)
def read_stats(detector: Detector = Depends(get_detector)) -> StatsResponse:
    """Return pipeline throughput and latency counters."""
    stats: PipelineStats = detector.stats
    payload = stats.to_dict()
    return StatsResponse(
        processed=int(payload["processed"]),
        allowed=int(payload["allowed"]),
        review=int(payload["review"]),
        challenged=int(payload["challenged"]),
        blocked=int(payload["blocked"]),
        throughput_per_second=float(payload["throughput_per_second"]),
        mean_latency_ms=float(payload["mean_latency_ms"]),
        max_latency_ms=float(payload["max_latency_ms"]),
    )


_ = Policy
