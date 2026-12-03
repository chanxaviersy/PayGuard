"""Core domain types for payment fraud detection."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone


class PaymentMethod(str, enum.Enum):
    """Payment instrument used for a transaction."""

    CARD = "card"
    BANK_TRANSFER = "bank_transfer"
    DIGITAL_WALLET = "digital_wallet"
    CRYPTO = "crypto"
    CASH = "cash"


class TransactionStatus(str, enum.Enum):
    """Lifecycle state of a payment attempt."""

    PENDING = "pending"
    APPROVED = "approved"
    DECLINED = "declined"
    REVIEWED = "reviewed"
    BLOCKED = "blocked"


class RiskTier(str, enum.Enum):
    """Risk band assigned to a scored transaction."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Decision(str, enum.Enum):
    """Action taken on a scored transaction."""

    ALLOW = "allow"
    ALLOW_WITH_REVIEW = "allow_with_review"
    CHALLENGE = "challenge"
    BLOCK = "block"


@dataclass(frozen=True)
class Transaction:
    """A single payment attempt.

    Attributes mirror the fields a payment processor would receive from a
    checkout: who is paying, for what, from where, and how much.
    """

    transaction_id: str
    customer_id: str
    merchant_id: str
    amount: float
    currency: str
    timestamp: datetime
    payment_method: PaymentMethod
    ip_address: str
    device_id: str
    country_code: str
    card_bin: str | None = None
    is_fraud: bool = False
    fraud_type: str | None = None

    @property
    def hour_of_day(self) -> int:
        """Local hour of the transaction, used for behavioural profiling."""
        return self.timestamp.hour

    @property
    def day_of_week(self) -> int:
        """Day of the week, Monday being zero."""
        return self.timestamp.weekday()


@dataclass
class RiskScore:
    """Model output for one transaction, together with the decision taken."""

    transaction_id: str
    fraud_probability: float
    risk_tier: RiskTier
    decision: Decision
    top_reasons: list[str] = field(default_factory=list)
    scored_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def requires_action(self) -> bool:
        """Whether the transaction needs intervention beyond automatic approval."""
        return self.decision in (Decision.ALLOW_WITH_REVIEW, Decision.CHALLENGE, Decision.BLOCK)


def utcnow() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)
