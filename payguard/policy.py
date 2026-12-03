"""Risk scoring policy: mapping fraud probability to an operational decision.

The policy is deliberately explicit rather than a single hard-coded cutoff.
Each tier maps to a decision and carries the review queue it lands in, which
is what a payments operations team actually works from.
"""

from __future__ import annotations

from dataclasses import dataclass

from payguard.domain import Decision, RiskTier

# Probability cut points separating the four risk tiers.
TIER_THRESHOLDS: dict[RiskTier, float] = {
    RiskTier.CRITICAL: 0.85,
    RiskTier.HIGH: 0.60,
    RiskTier.MEDIUM: 0.30,
    RiskTier.LOW: 0.0,
}

# The action taken in each tier.
TIER_DECISION: dict[RiskTier, Decision] = {
    RiskTier.CRITICAL: Decision.BLOCK,
    RiskTier.HIGH: Decision.CHALLENGE,
    RiskTier.MEDIUM: Decision.ALLOW_WITH_REVIEW,
    RiskTier.LOW: Decision.ALLOW,
}

# Human-readable explanations for the operational review queue.
TIER_LABEL: dict[RiskTier, str] = {
    RiskTier.CRITICAL: "Critical risk — transaction blocked pending investigation",
    RiskTier.HIGH: "High risk — step-up authentication required",
    RiskTier.MEDIUM: "Medium risk — queued for manual review",
    RiskTier.LOW: "Low risk — approved automatically",
}

# Ordered from most to least severe.
TIER_ORDER = [
    RiskTier.CRITICAL,
    RiskTier.HIGH,
    RiskTier.MEDIUM,
    RiskTier.LOW,
]


def tier_for(probability: float) -> RiskTier:
    """Return the risk tier for a fraud probability."""
    if probability >= TIER_THRESHOLDS[RiskTier.CRITICAL]:
        return RiskTier.CRITICAL
    if probability >= TIER_THRESHOLDS[RiskTier.HIGH]:
        return RiskTier.HIGH
    if probability >= TIER_THRESHOLDS[RiskTier.MEDIUM]:
        return RiskTier.MEDIUM
    return RiskTier.LOW


def decision_for(tier: RiskTier) -> Decision:
    """Return the operational decision for a risk tier."""
    return TIER_DECISION[tier]


def label_for(tier: RiskTier) -> str:
    """Return the operator-facing label for a risk tier."""
    return TIER_LABEL[tier]


@dataclass(frozen=True)
class Policy:
    """A configurable decision policy.

    Attributes:
        block_threshold: Probability at or above which a transaction is blocked.
        challenge_threshold: Probability at or above which step-up auth applies.
        review_threshold: Probability at or above which manual review is queued.
        require_reason_count: Minimum number of reasons to surface to an analyst.
    """

    block_threshold: float = TIER_THRESHOLDS[RiskTier.CRITICAL]
    challenge_threshold: float = TIER_THRESHOLDS[RiskTier.HIGH]
    review_threshold: float = TIER_THRESHOLDS[RiskTier.MEDIUM]
    require_reason_count: int = 2

    def evaluate(self, probability: float) -> tuple[RiskTier, Decision]:
        """Map a probability to a tier and decision."""
        if probability >= self.block_threshold:
            return RiskTier.CRITICAL, Decision.BLOCK
        if probability >= self.challenge_threshold:
            return RiskTier.HIGH, Decision.CHALLENGE
        if probability >= self.review_threshold:
            return RiskTier.MEDIUM, Decision.ALLOW_WITH_REVIEW
        return RiskTier.LOW, Decision.ALLOW

    def tune(
        self,
        target_recall: float,
        probabilities: list[float],
        labels: list[int],
    ) -> tuple["Policy", float]:
        """Choose a block threshold that meets a recall target.

        The threshold is the lowest one that still catches at least
        ``target_recall`` of the fraudulent transactions.
        """
        if not probabilities:
            return self, self.block_threshold

        pairs = sorted(zip(probabilities, labels), key=lambda pair: pair[0], reverse=True)
        total_fraud = sum(labels)
        if total_fraud == 0:
            return self, self.block_threshold

        candidates = sorted({p for p in probabilities}, reverse=True)
        best = candidates[-1]
        for threshold in candidates:
            caught = sum(1 for p, label in pairs if p >= threshold and label == 1)
            if caught / total_fraud >= target_recall:
                best = threshold
                break
        else:
            best = candidates[0]

        return (
            Policy(
                block_threshold=best,
                challenge_threshold=self.challenge_threshold,
                review_threshold=self.review_threshold,
                require_reason_count=self.require_reason_count,
            ),
            best,
        )
