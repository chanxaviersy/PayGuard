"""Tests for the risk policy and decision thresholds."""

from __future__ import annotations

from payguard.domain import Decision, RiskTier
from payguard.policy import Policy, decision_for, label_for, tier_for


def test_probability_maps_to_tier() -> None:
    """Probabilities fall into the expected risk bands."""
    assert tier_for(0.0) == RiskTier.LOW
    assert tier_for(0.29) == RiskTier.LOW
    assert tier_for(0.30) == RiskTier.MEDIUM
    assert tier_for(0.59) == RiskTier.MEDIUM
    assert tier_for(0.60) == RiskTier.HIGH
    assert tier_for(0.84) == RiskTier.HIGH
    assert tier_for(0.85) == RiskTier.CRITICAL
    assert tier_for(1.0) == RiskTier.CRITICAL


def test_tier_maps_to_decision() -> None:
    """Each tier carries the expected operational action."""
    assert decision_for(RiskTier.LOW) == Decision.ALLOW
    assert decision_for(RiskTier.MEDIUM) == Decision.ALLOW_WITH_REVIEW
    assert decision_for(RiskTier.HIGH) == Decision.CHALLENGE
    assert decision_for(RiskTier.CRITICAL) == Decision.BLOCK


def test_every_tier_has_a_label() -> None:
    """Each tier has an operator-facing explanation."""
    for tier in RiskTier:
        assert label_for(tier)


def test_policy_evaluate_matches_tier_function() -> None:
    """The configurable policy agrees with the fixed tier mapping."""
    policy = Policy()
    for probability in (0.0, 0.2, 0.45, 0.7, 0.95):
        tier, decision = policy.evaluate(probability)
        assert tier == tier_for(probability)
        assert decision == decision_for(tier)


def test_policy_thresholds_are_respected() -> None:
    """Raising the block threshold makes blocking less aggressive."""
    permissive = Policy(block_threshold=0.95, challenge_threshold=0.9, review_threshold=0.5)
    strict = Policy(block_threshold=0.5, challenge_threshold=0.4, review_threshold=0.3)
    assert strict.evaluate(0.6)[1] == Decision.BLOCK
    assert permissive.evaluate(0.6)[1] == Decision.ALLOW_WITH_REVIEW


def test_tuning_meets_the_recall_target() -> None:
    """A tuned threshold catches at least the requested share of fraud."""
    probabilities = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    labels = [1, 1, 1, 1, 1, 0, 0, 0]
    policy, threshold = Policy().tune(0.8, probabilities, labels)
    caught = sum(1 for p, label in zip(probabilities, labels) if p >= threshold and label == 1)
    assert caught / sum(labels) >= 0.8
    assert policy.block_threshold == threshold


def test_tuning_handles_an_empty_input() -> None:
    """Tuning with no data leaves the policy unchanged."""
    policy, threshold = Policy().tune(0.9, [], [])
    assert threshold == policy.block_threshold


def test_tuning_handles_no_fraud_in_labels() -> None:
    """Tuning with no positive examples does not crash."""
    policy, threshold = Policy().tune(0.9, [0.5, 0.4], [0, 0])
    assert threshold == policy.block_threshold
