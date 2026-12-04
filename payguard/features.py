"""Feature engineering for streaming fraud detection.

The feature set combines three families of signals:

* **Point-in-time attributes** — amount, hour, country, payment method.
* **Customer velocity features** — counts and sums over sliding time windows.
* **Deviation features** — how far the current transaction departs from the
  customer's own established baseline.

Velocity features are computed with a streaming state store so the same code
path serves both batch training and live scoring.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from payguard.domain import PaymentMethod, Transaction

# Sliding windows used for velocity features, in minutes.
SHORT_WINDOW_MINUTES = 5
MEDIUM_WINDOW_MINUTES = 60
LONG_WINDOW_MINUTES = 24 * 60

FEATURE_NAMES = [
    "amount",
    "log_amount",
    "amount_zscore",
    "amount_ratio_to_mean",
    "hour_of_day",
    "is_night",
    "day_of_week",
    "is_weekend",
    "country_risk",
    "is_high_risk_country",
    "is_home_country",
    "country_mismatch",
    "device_known",
    "device_seen_before",
    "ip_prefix_risk",
    "payment_method_risk",
    "is_crypto",
    "velocity_short_count",
    "velocity_medium_count",
    "velocity_long_count",
    "velocity_short_amount",
    "velocity_medium_amount",
    "short_window_burst",
    "merchant_fraud_rate",
    "customer_amount_std",
    "customer_transaction_count",
    "distinct_devices_24h",
    "distinct_countries_24h",
    "is_card_testing_amount",
    "has_card_bin",
]


class _Window:
    """A sliding window of recent events for one entity."""

    def __init__(self, minutes: int) -> None:
        self.minutes = minutes
        self.events: deque[tuple[datetime, float]] = deque()

    def add(self, timestamp: datetime, amount: float) -> None:
        self.events.append((timestamp, amount))

    def prune(self, now: datetime) -> None:
        cutoff = now - timedelta(minutes=self.minutes)
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def count(self) -> int:
        return len(self.events)

    def total(self) -> float:
        return sum(amount for _, amount in self.events)


@dataclass
class CustomerState:
    """Rolling behavioural state maintained for one customer."""

    amounts: list[float] = field(default_factory=list)
    devices: set[str] = field(default_factory=set)
    countries: set[str] = field(default_factory=set)
    total_transactions: int = 0
    known_devices: set[str] = field(default_factory=set)
    windows: dict[str, _Window] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for minutes in (SHORT_WINDOW_MINUTES, MEDIUM_WINDOW_MINUTES, LONG_WINDOW_MINUTES):
            self.windows[str(minutes)] = _Window(minutes)

    @property
    def amount_mean(self) -> float:
        if not self.amounts:
            return 0.0
        return sum(self.amounts) / len(self.amounts)

    @property
    def amount_std(self) -> float:
        if len(self.amounts) < 2:
            return 0.0
        mean = self.amount_mean
        variance = sum((a - mean) ** 2 for a in self.amounts) / (len(self.amounts) - 1)
        return math.sqrt(variance)

    def window_count(self, minutes: int) -> int:
        return self.windows[str(minutes)].count()

    def window_total(self, minutes: int) -> float:
        return self.windows[str(minutes)].total()


class FeatureStore:
    """Streaming feature store backed by per-customer rolling state."""

    def __init__(self, country_risk: dict[str, float] | None = None) -> None:
        self.country_risk = country_risk or DEFAULT_COUNTRY_RISK
        self._customers: dict[str, CustomerState] = defaultdict(CustomerState)
        self._merchant_fraud_rate: dict[str, float] = {}
        self._merchant_counts: dict[str, int] = defaultdict(int)
        self._merchant_frauds: dict[str, int] = defaultdict(int)

    def observe_outcome(self, merchant_id: str, is_fraud: bool) -> None:
        """Record a resolved outcome so merchant risk can be estimated."""
        self._merchant_counts[merchant_id] += 1
        if is_fraud:
            self._merchant_frauds[merchant_id] += 1

    def merchant_risk(self, merchant_id: str) -> float:
        """Return the observed fraud rate for a merchant, with smoothing."""
        count = self._merchant_counts.get(merchant_id, 0)
        if count == 0:
            return self._merchant_fraud_rate.get(merchant_id, 0.01)
        frauds = self._merchant_frauds.get(merchant_id, 0)
        return (frauds + 1.0) / (count + 20.0)

    def _state(self, customer_id: str) -> CustomerState:
        return self._customers[customer_id]

    def featurize(self, transaction: Transaction, update: bool = True) -> dict[str, float]:
        """Compute the feature vector for one transaction.

        Args:
            transaction: The transaction to featurize.
            update: When true, roll the transaction into the customer state.
        """
        state = self._state(transaction.customer_id)
        now = transaction.timestamp

        if update:
            for window in state.windows.values():
                window.prune(now)
                window.add(now, transaction.amount)

        amount = transaction.amount
        mean = state.amount_mean
        std = state.amount_std
        # With a flat history the standard deviation is zero, so the z-score is
        # undefined. Fall back to the ratio against the mean, which still
        # separates an unusual amount from a uniform baseline.
        if std > 1e-6:
            zscore = (amount - mean) / std
        else:
            zscore = (amount - mean) / mean if mean > 1e-6 else 0.0
        ratio = amount / mean if mean > 1e-6 else 0.0

        device_known = transaction.device_id in state.known_devices
        short_count = state.window_count(SHORT_WINDOW_MINUTES)
        medium_count = state.window_count(MEDIUM_WINDOW_MINUTES)
        long_count = state.window_count(LONG_WINDOW_MINUTES)

        country_risk = self.country_risk.get(transaction.country_code, 0.4)
        home_country = state.countries and transaction.country_code in state.countries

        features = {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "amount_zscore": zscore,
            "amount_ratio_to_mean": ratio,
            "hour_of_day": float(transaction.hour_of_day),
            "is_night": float(transaction.hour_of_day < 6 or transaction.hour_of_day >= 23),
            "day_of_week": float(transaction.day_of_week),
            "is_weekend": float(transaction.day_of_week >= 5),
            "country_risk": country_risk,
            "is_high_risk_country": float(country_risk >= 0.7),
            "is_home_country": float(bool(home_country)),
            "country_mismatch": float(bool(home_country) and country_risk >= 0.7),
            "device_known": float(device_known),
            "device_seen_before": float(device_known),
            "ip_prefix_risk": self._ip_prefix_risk(transaction.ip_address),
            "payment_method_risk": PAYMENT_METHOD_RISK.get(transaction.payment_method, 0.3),
            "is_crypto": float(transaction.payment_method == PaymentMethod.CRYPTO),
            "velocity_short_count": float(short_count),
            "velocity_medium_count": float(medium_count),
            "velocity_long_count": float(long_count),
            "velocity_short_amount": state.window_total(SHORT_WINDOW_MINUTES),
            "velocity_medium_amount": state.window_total(MEDIUM_WINDOW_MINUTES),
            "short_window_burst": float(short_count >= 3),
            "merchant_fraud_rate": self.merchant_risk(transaction.merchant_id),
            "customer_amount_std": std,
            "customer_transaction_count": float(state.total_transactions),
            "distinct_devices_24h": float(len(state.devices)),
            "distinct_countries_24h": float(len(state.countries)),
            "is_card_testing_amount": float(amount <= 5.0),
            "has_card_bin": float(transaction.card_bin is not None),
        }

        if update:
            state.amounts.append(amount)
            if len(state.amounts) > 50:
                state.amounts.pop(0)
            state.known_devices.add(transaction.device_id)
            state.devices.add(transaction.device_id)
            state.countries.add(transaction.country_code)
            state.total_transactions += 1
            self.observe_outcome(transaction.merchant_id, transaction.is_fraud)

        return features

    @staticmethod
    def _ip_prefix_risk(ip_address: str) -> float:
        """Approximate risk from the IP's first octet."""
        try:
            first = int(ip_address.split(".")[0])
        except (ValueError, IndexError):
            return 0.5
        if first < 30:
            return 0.9
        if first < 100:
            return 0.5
        if first < 170:
            return 0.2
        if first < 220:
            return 0.4
        return 0.8


DEFAULT_COUNTRY_RISK = {
    "HK": 0.05,
    "CN": 0.20,
    "SG": 0.10,
    "JP": 0.08,
    "US": 0.15,
    "GB": 0.12,
    "AU": 0.10,
    "TW": 0.15,
    "NG": 0.85,
    "RU": 0.90,
    "VE": 0.80,
    "UA": 0.78,
    "RO": 0.65,
}

PAYMENT_METHOD_RISK = {
    PaymentMethod.CARD: 0.25,
    PaymentMethod.BANK_TRANSFER: 0.20,
    PaymentMethod.DIGITAL_WALLET: 0.35,
    PaymentMethod.CRYPTO: 0.75,
    PaymentMethod.CASH: 0.15,
}


def featurize_transactions(
    transactions: list[Transaction],
    store: FeatureStore | None = None,
) -> tuple[list[dict[str, float]], list[float]]:
    """Featurize a list of transactions in chronological order.

    Returns the feature rows and the label vector.
    """
    store = store or FeatureStore()
    ordered = sorted(transactions, key=lambda t: t.timestamp)
    rows: list[dict[str, float]] = []
    labels: list[float] = []
    for transaction in ordered:
        rows.append(store.featurize(transaction))
        labels.append(float(transaction.is_fraud))
    return rows, labels


def to_matrix(
    rows: list[dict[str, float]], feature_names: list[str] | None = None
) -> list[list[float]]:
    """Convert feature dictionaries into a dense matrix."""
    names = feature_names or FEATURE_NAMES
    return [[float(row.get(name, 0.0)) for name in names] for row in rows]


# The features that are indicators: they are either 0.0 or 1.0 and
# nothing else.
#
# Standardizing a sparse indicator is not meaningful and is numerically
# hostile. `country_mismatch` fires on a small fraction of the stream,
# so its standard deviation is tiny, and dividing by it produces values
# of 60-70 standard deviations. Those values overflow the intermediate
# arithmetic inside scikit-learn's solver even though the fitted
# coefficients come out fine, which shows up as hundreds of
# "overflow encountered in matmul" warnings and makes the training run
# look broken when it is not.
#
# An indicator also has no units to standardize. A distance in
# kilometres and a distance in miles are the same kind of number and
# the comparison between them means something. A flag is a flag, and
# rescaling it changes the flag into a number that is harder to read.
BINARY_FEATURES = frozenset(
    {
        "is_night",
        "is_weekend",
        "is_high_risk_country",
        "is_home_country",
        "country_mismatch",
        "device_known",
        "device_seen_before",
        "is_crypto",
        "short_window_burst",
        "is_card_testing_amount",
        "has_card_bin",
    }
)


class BinaryAwareScaler:
    """A standard scaler that leaves binary indicators alone.

    It behaves exactly like scikit-learn's ``StandardScaler`` for every
    continuous feature, and passes binary indicators through unchanged.

    The class lives in this module rather than in ``model`` so that a
    scaler pickled into ``model.joblib`` can always be unpickled: the
    path ``payguard.features.BinaryAwareScaler`` is part of the
    package's public surface.

    Attributes:
        feature_names: The names of the features, in matrix order.
    """

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.mean_: list[float] = []
        self.scale_: list[float] = []
        self.binary_mask_: list[bool] = []
        self.n_features_in_: int = 0

    def fit(self, matrix: np.ndarray) -> "BinaryAwareScaler":
        """Fit the scaler to a matrix of features."""
        array = np.asarray(matrix, dtype=float)
        if array.ndim != 2:
            raise ValueError("the feature matrix must be two-dimensional")

        self.n_features_in_ = array.shape[1]
        names = self.feature_names
        if len(names) != array.shape[1]:
            names = list(FEATURE_NAMES[: array.shape[1]])

        self.binary_mask_ = [name in BINARY_FEATURES for name in names]

        means = array.mean(axis=0)
        scales = array.std(axis=0)
        # A feature that never varies has no scale, so dividing by it
        # would produce a division by zero. The scale is set to one and
        # the value is left as it is.
        scales = np.where(scales == 0.0, 1.0, scales)

        self.mean_ = [float(value) for value in means]
        self.scale_ = [float(value) for value in scales]
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Scale a matrix of features.

        Binary indicators are returned unchanged, and the continuous
        features are centred and scaled.
        """
        array = np.asarray(matrix, dtype=float)
        if not self.mean_:
            raise ValueError("the scaler has not been fitted")

        if array.shape[1] != len(self.mean_):
            raise ValueError(
                f"expected {len(self.mean_)} features, got {array.shape[1]}"
            )

        result = array.astype(float, copy=True)
        for index, is_binary in enumerate(self.binary_mask_):
            if is_binary:
                continue
            result[:, index] = (result[:, index] - self.mean_[index]) / self.scale_[
                index
            ]
        return result

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        """Fit the scaler and scale the matrix in one step."""
        return self.fit(matrix).transform(matrix)

    def inverse_transform(self, matrix: np.ndarray) -> np.ndarray:
        """Undo the scaling of a matrix of features."""
        array = np.asarray(matrix, dtype=float)
        if not self.mean_:
            raise ValueError("the scaler has not been fitted")

        result = array.astype(float, copy=True)
        for index, is_binary in enumerate(self.binary_mask_):
            if is_binary:
                continue
            result[:, index] = (
                result[:, index] * self.scale_[index] + self.mean_[index]
            )
        return result
