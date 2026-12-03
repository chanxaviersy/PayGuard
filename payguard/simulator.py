"""Synthetic transaction stream generator.

The generator produces a labelled stream that mixes several realistic fraud
patterns with legitimate traffic. Every transaction carries a ground-truth
``is_fraud`` label and, when fraudulent, the pattern that produced it.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from payguard.domain import PaymentMethod, Transaction

CUSTOMER_COUNT = 400
MERCHANT_COUNT = 60

LEGIT_COUNTRIES = ["HK", "HK", "HK", "CN", "SG", "JP", "US", "GB", "AU", "TW"]
HIGH_RISK_COUNTRIES = ["NG", "RU", "VE", "UA", "RO"]

FRAUD_PATTERNS = [
    "card_testing",
    "account_takeover",
    "velocity_burst",
    "geo_mismatch",
    "amount_spike",
    "bot_farm",
]


@dataclass(frozen=True)
class CustomerProfile:
    """Long-lived behavioural traits of a customer."""

    customer_id: str
    home_country: str
    typical_amount_mean: float
    typical_amount_std: float
    usual_hour: int
    active_devices: tuple[str, ...]
    payment_method: PaymentMethod


@dataclass(frozen=True)
class MerchantProfile:
    """Static characteristics of a merchant."""

    merchant_id: str
    category: str
    typical_amount_mean: float
    fraud_rate: float


def _make_customers(rng: random.Random) -> list[CustomerProfile]:
    customers = []
    for index in range(CUSTOMER_COUNT):
        customer_id = f"CUST-{index:05d}"
        home_country = rng.choices(LEGIT_COUNTRIES, weights=[45, 15, 12, 6, 6, 5, 4, 3, 2, 2])[0]
        mean = rng.lognormvariate(4.2, 0.9)
        devices = tuple(f"DEV-{customer_id[5:]}-{d}" for d in range(rng.randint(1, 3)))
        customers.append(
            CustomerProfile(
                customer_id=customer_id,
                home_country=home_country,
                typical_amount_mean=round(mean, 2),
                typical_amount_std=round(mean * rng.uniform(0.2, 0.5), 2),
                usual_hour=rng.randint(7, 23),
                active_devices=devices,
                payment_method=rng.choices(
                    list(PaymentMethod), weights=[55, 20, 20, 3, 2]
                )[0],
            )
        )
    return customers


def _make_merchants(rng: random.Random) -> list[MerchantProfile]:
    categories = [
        "electronics",
        "apparel",
        "groceries",
        "travel",
        "gaming",
        "digital_goods",
        "subscription",
        "furniture",
    ]
    merchants = []
    for index in range(MERCHANT_COUNT):
        merchants.append(
            MerchantProfile(
                merchant_id=f"MERCH-{index:04d}",
                category=rng.choice(categories),
                typical_amount_mean=round(rng.lognormvariate(4.0, 1.0), 2),
                fraud_rate=rng.uniform(0.002, 0.03),
            )
        )
    return merchants


def _random_ip(rng: random.Random) -> str:
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def _card_bin(rng: random.Random) -> str:
    return str(rng.randint(400000, 559999))[:6]


def _legitimate_transaction(
    rng: random.Random,
    customer: CustomerProfile,
    merchant: MerchantProfile,
    timestamp: datetime,
    index: int,
) -> Transaction:
    amount = max(
        1.0,
        rng.gauss(customer.typical_amount_mean, customer.typical_amount_std) * rng.uniform(0.7, 1.4),
    )
    method = customer.payment_method
    if rng.random() < 0.15:
        method = rng.choice(list(PaymentMethod))
    return Transaction(
        transaction_id=f"TX-{index:09d}",
        customer_id=customer.customer_id,
        merchant_id=merchant.merchant_id,
        amount=round(amount, 2),
        currency=rng.choice(["HKD", "USD", "CNY", "EUR", "JPY"]),
        timestamp=timestamp,
        payment_method=method,
        ip_address=_random_ip(rng),
        device_id=rng.choice(customer.active_devices),
        country_code=customer.home_country,
        card_bin=_card_bin(rng) if method == PaymentMethod.CARD else None,
        is_fraud=False,
    )


def _fraud_transaction(
    rng: random.Random,
    customer: CustomerProfile,
    merchant: MerchantProfile,
    timestamp: datetime,
    index: int,
    pattern: str,
) -> Transaction:
    base = dict(
        transaction_id=f"TX-{index:09d}",
        customer_id=customer.customer_id,
        merchant_id=merchant.merchant_id,
        currency=rng.choice(["HKD", "USD", "EUR"]),
        timestamp=timestamp,
        payment_method=PaymentMethod.CARD,
        ip_address=_random_ip(rng),
        device_id=f"DEV-UNKNOWN-{rng.randint(1000, 9999)}",
        country_code=customer.home_country,
        card_bin=_card_bin(rng),
        is_fraud=True,
        fraud_type=pattern,
    )

    if pattern == "card_testing":
        base.update(
            amount=round(rng.uniform(1.0, 5.0), 2),
            country_code=customer.home_country,
            device_id=rng.choice(customer.active_devices),
        )
    elif pattern == "account_takeover":
        base.update(
            amount=round(rng.uniform(500.0, 4000.0), 2),
            country_code=rng.choice(HIGH_RISK_COUNTRIES),
            device_id=f"DEV-UNKNOWN-{rng.randint(1000, 9999)}",
        )
    elif pattern == "velocity_burst":
        base.update(
            amount=round(rng.uniform(50.0, 900.0), 2),
            country_code=customer.home_country,
            device_id=rng.choice(customer.active_devices),
        )
    elif pattern == "geo_mismatch":
        base.update(
            amount=round(rng.uniform(80.0, 1500.0), 2),
            country_code=rng.choice(HIGH_RISK_COUNTRIES),
            device_id=rng.choice(customer.active_devices),
        )
    elif pattern == "amount_spike":
        base.update(
            amount=round(customer.typical_amount_mean * rng.uniform(8.0, 25.0), 2),
            country_code=customer.home_country,
            device_id=rng.choice(customer.active_devices),
        )
    else:  # bot_farm
        base.update(
            amount=round(rng.uniform(20.0, 400.0), 2),
            country_code=rng.choice(HIGH_RISK_COUNTRIES),
            device_id=f"DEV-FARM-{rng.randint(100, 199)}",
            payment_method=PaymentMethod.DIGITAL_WALLET,
        )
    return Transaction(**base)  # type: ignore[arg-type]


def generate_stream(
    n_transactions: int = 50_000,
    fraud_rate: float = 0.035,
    seed: int = 20240715,
    start: datetime | None = None,
) -> Iterator[Transaction]:
    """Yield a labelled stream of transactions.

    Args:
        n_transactions: Total number of transactions to produce.
        fraud_rate: Target proportion of fraudulent transactions.
        seed: Random seed for reproducibility.
        start: Timestamp of the first transaction.
    """
    rng = random.Random(seed)
    customers = _make_customers(rng)
    merchants = _make_merchants(rng)
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)

    merchant_weights = [m.fraud_rate for m in merchants]

    for index in range(n_transactions):
        timestamp = start + timedelta(
            seconds=rng.randint(0, 90 * 24 * 3600),
            minutes=rng.randint(0, 59),
        )
        customer = rng.choice(customers)
        merchant = rng.choices(merchants, weights=merchant_weights)[0]

        if rng.random() < fraud_rate:
            pattern = rng.choices(
                FRAUD_PATTERNS, weights=[18, 22, 20, 18, 12, 10]
            )[0]
            yield _fraud_transaction(rng, customer, merchant, timestamp, index, pattern)
        else:
            yield _legitimate_transaction(rng, customer, merchant, timestamp, index)


def generate_burst_stream(
    customer_id: str,
    n_transactions: int = 12,
    seed: int = 7,
    start: datetime | None = None,
) -> list[Transaction]:
    """Generate a burst of rapid transactions for one customer.

    Used to exercise the velocity feature in a controlled way.
    """
    rng = random.Random(seed)
    customers = _make_customers(rng)
    merchants = _make_merchants(rng)
    customer = next((c for c in customers if c.customer_id == customer_id), customers[0])
    start = start or datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    return [
        _fraud_transaction(
            rng, customer, merchants[0], start + timedelta(seconds=3 * i), i, "velocity_burst"
        )
        for i in range(n_transactions)
    ]
