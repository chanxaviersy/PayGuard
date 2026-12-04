# PayGuard

Real-time payment fraud detection for card and wallet transactions. A streaming feature store computes per-customer behavioural signals on the fly, a gradient boosting classifier scores each payment, and an explicit policy turns the probability into an operational decision — allow, review, challenge, or block.

The project is self-contained: it generates its own labelled transaction stream, trains its own model, and serves scoring over HTTP.

## 繁體中文（香港）

PayGuard 是一個即時支付欺詐偵測系統，處理信用卡同電子錢包交易。串流式特徵儲存庫會即時計算每位客戶嘅行為訊號，gradient boosting 分類器為每筆交易打分，最後由一套明文規則將概率轉化成實際營運決定 —— 批准、覆核、要求驗證，或者攔截。

專案完全自足：自己產生帶標籤嘅交易串流、自己訓練模型，並且透過 HTTP 提供打分服務。

**主要功能**

- **串流式特徵工程** —— 以 5 分鐘、1 小時、24 小時三個滑動窗口，逐一計算每名客戶嘅交易頻率同金額總和，全部增量式運算。
- **偏離訊號** —— 每筆金額都會同該客戶自己嘅歷史平均數同標準差比較，令模型學識到「對呢位客戶嚟講」咩先算異常，而唔係用一個全體通用嘅門檻。
- **六種欺詐模式** —— 信用卡試探、帳戶接管、連續高頻交易、地理異常、金額飆升，同埋機械人農場，每一種都有獨立嘅行為特徵。
- **明文決策規則** —— 四個風險級別，針對攔截、額外身份驗證（step-up authentication）同埋人工覆核各自設有門檻。
- **人類可讀嘅原因** —— 每筆交易都附帶付款分析員可以直接採取行動嘅解釋。
- **實測吞吐量** —— 系統會報告每秒交易數同每筆交易延遲。

**結果**

以 50,000 筆產生嘅交易訓練，採用按時間先後切割，所以測試集係「之後」嘅流量，而唔係隨機抽樣。

| 指標 | PayGuard | 線性基準模型 |
|---|---|---|
| Precision | 0.946 | 0.653 |
| Recall | 0.924 | 0.956 |
| F1 | **0.935** | 0.776 |
| ROC AUC | **0.9954** | 0.9941 |
| Average precision | **0.966** | — |

Boosted 模型用略低嘅 recall 換取明顯較高嘅 precision。喺欺詐偵測上呢個取捨好重要：每一個假陽性都會令分析員多花一次人手覆核。

**四個決策級別**

| 級別 | 決定 | 意思 |
|---|---|---|
| `low` | `allow` | 直接批准 |
| `medium` | `allow_with_review` | 批准，但列入覆核名單 |
| `high` | `challenge` | 要求額外身份驗證（例如一次性密碼） |
| `critical` | `block` | 直接攔截 |

**技術棧**

| 層面 | 採用方案 |
|---|---|
| 模型 | scikit-learn `HistGradientBoostingClassifier`，以 sigmoid 校準 |
| 特徵 | 以 NumPy 寫成嘅串流式特徵儲存庫 |
| 服務 | FastAPI、Uvicorn |
| 持久化 | joblib（模型連同 scaler 同門檻一併存放） |
| 測試 | pytest、httpx |

## Highlights

- **Streaming feature engineering** — sliding-window velocity counts and sums over 5-minute, 1-hour, and 24-hour windows, computed incrementally per customer.
- **Deviation signals** — each amount is compared against the customer's own established mean and standard deviation, so the model learns what is unusual *for that customer* rather than a global threshold.
- **Six fraud patterns** — card testing, account takeover, velocity bursts, geographic mismatch, amount spikes, and bot farms, each generated with distinct behavioural signatures.
- **Explicit decision policy** — four risk tiers with separate thresholds for blocking, step-up authentication, and manual review.
- **Human-readable reasons** — every scored transaction carries explanations a payments analyst can act on.
- **Measured throughput** — the pipeline reports transactions per second and per-transaction latency.

## Results

Trained on 50,000 generated transactions with a chronological split, so the test set is later traffic rather than a random shuffle.

| Metric | PayGuard | Linear baseline |
|---|---|---|
| Precision | 0.946 | 0.653 |
| Recall | 0.924 | 0.956 |
| F1 | **0.935** | 0.776 |
| ROC AUC | **0.9954** | 0.9941 |
| Average precision | **0.966** | — |

The boosted model trades the baseline's slightly higher recall for substantially better precision, which matters in fraud detection: every false positive costs an analyst a manual review.

Top features by permutation importance:

| Feature | Weight | Why it matters |
|---|---|---|
| `has_card_bin` | 0.569 | Fraudulent card transactions carry a BIN; legitimate cash and wallet payments do not |
| `amount_ratio_to_mean` | 0.173 | Amount relative to the customer's own typical spend |
| `is_card_testing_amount` | 0.141 | Very low-value transactions, characteristic of stolen-card validation |
| `country_risk` | 0.091 | Jurisdiction risk of the transaction origin |

Reproduce with `python -m payguard.train --transactions 50000`; full metrics land in `artifacts/evaluation.json`.

## Stack

| Layer | Choice |
|---|---|
| Model | scikit-learn `HistGradientBoostingClassifier`, sigmoid-calibrated |
| Features | Custom streaming feature store over NumPy |
| Serving | FastAPI, Uvicorn |
| Persistence | joblib (model plus scaler and thresholds in one bundle) |
| Tests | pytest, httpx |

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m payguard.train --transactions 50000   # trains and writes artefacts/
uvicorn payguard.server:app --reload
```

The API is served at http://127.0.0.1:8000 with documentation at `/docs`.

### Score a payment

```bash
curl -X POST http://127.0.0.1:8000/api/v1/score \
  -H 'Content-Type: application/json' \
  -d '{
        "transaction_id": "TX-1001",
        "customer_id": "CUST-00001",
        "merchant_id": "MERCH-0001",
        "amount": 3200.00,
        "currency": "HKD",
        "payment_method": "card",
        "ip_address": "91.240.118.22",
        "device_id": "DEV-UNKNOWN-99",
        "country_code": "NG",
        "card_bin": "453201"
      }'
```

```json
{
  "transaction_id": "TX-1001",
  "fraud_probability": 0.9904,
  "risk_tier": "critical",
  "decision": "block",
  "top_reasons": [
    "Multiple attempts within 3 in a short window",
    "Transaction country differs from the customer's usual location"
  ],
  "requires_action": true
}
```

Ordinary traffic scores low and is approved automatically:

```json
{
  "transaction_id": "TX-1002",
  "fraud_probability": 0.0005,
  "risk_tier": "low",
  "decision": "allow",
  "top_reasons": ["Low risk — approved automatically"],
  "requires_action": false
}
```

### Other endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and whether a model is loaded |
| `GET` | `/api/v1/policy` | Active decision thresholds |
| `GET` | `/api/v1/stats` | Throughput and latency counters |
| `POST` | `/api/v1/score` | Score a single transaction |

## How detection works

### 1. Feature extraction

Thirty-two features are derived for every transaction, in three families:

- **Point-in-time** — amount, log amount, hour, day of week, country risk, payment method risk.
- **Velocity** — transaction counts and amount sums in the 5-minute, 1-hour, and 24-hour windows, plus a burst flag.
- **Deviation** — z-score and ratio against the customer's own historical spend, distinct devices and countries in the last day, and the merchant's observed fraud rate.

Velocity and deviation features require history, which is why the store keeps rolling state per customer rather than relying on a stateless transform.

### 2. Scoring

A histogram gradient boosting model captures non-linear interactions between amount, velocity, and geography — for example, a moderately large amount is unremarkable for one customer and suspicious for another. Sigmoid calibration wraps the model so the output is a probability, which the decision thresholds are expressed in.

### 3. Decision

| Tier | Probability | Action |
|---|---|---|
| `low` | below 0.30 | Approve automatically |
| `medium` | 0.30 – 0.60 | Queue for manual review |
| `high` | 0.60 – 0.85 | Step-up authentication |
| `critical` | 0.85 and above | Block and investigate |

Thresholds are configurable, and `Policy.tune` searches for the lowest block threshold that still catches a target share of fraud — the training script uses this to set a threshold meeting 90% recall.

## Project structure

```
payguard/
├── domain.py      # Transaction, RiskScore, tiers, decisions
├── simulator.py   # labelled transaction stream generator
├── features.py    # streaming feature store and velocity windows
├── model.py       # training, evaluation, permutation importance
├── policy.py      # risk tiers, thresholds, threshold tuning
├── pipeline.py    # detector, broker abstraction, streaming pipeline
├── api.py         # FastAPI routes
├── server.py      # application factory and artefact loading
└── train.py       # training entry point
tests/
├── conftest.py            # shared fixtures
├── test_simulator.py      # generator correctness and pattern coverage
├── test_features.py       # feature store behaviour
├── test_policy.py         # threshold mapping and tuning
├── test_pipeline.py       # streaming, latency, throughput
└── test_model_and_api.py  # training metrics and HTTP endpoints
```

## Fraud patterns

| Pattern | Signature |
|---|---|
| `card_testing` | Very low-value card payments probing a stolen card |
| `account_takeover` | Large purchase from a high-risk country on an unknown device |
| `velocity_burst` | Many attempts in a short window |
| `geo_mismatch` | Purchase from a jurisdiction the customer never transacts in |
| `amount_spike` | Amount far above the customer's normal spend |
| `bot_farm` | Automated attempts sharing devices across accounts |

## Testing

```bash
pytest                    # 55 tests
```

The suite covers generator correctness, feature-store behaviour under velocity bursts, threshold tuning, pipeline throughput, and the HTTP surface.

## Notes and limitations

- **The data is synthetic.** The generator is designed to exhibit realistic correlations, but a model trained on it has not seen real fraud. Real deployment needs a representative historical dataset and a concept-drift strategy, since fraud patterns change faster than models retrain.
- **The broker is in-process.** `TransactionStream` is a bounded queue standing in for Kafka; the interface is deliberately narrow so a real consumer can be substituted.
- **Calibration matters.** The decision thresholds are expressed in probability terms, so an uncalibrated model would produce inconsistent operational behaviour even with good ranking.
- **Features carry no cross-request state at the API boundary.** Each `Detector` maintains its own rolling window, which suits a single-process deployment; a multi-worker setup would need shared state such as Redis.
