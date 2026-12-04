# ML Model Serving & Drift Monitoring on AWS

A diabetes-risk model served as a serverless API that **logs every prediction, detects when incoming patients stop looking like the training data, and retrains itself**. Everything is infrastructure-as-code (AWS CDK, Python).

Built on the CDC's Diabetes Health Indicators survey data (253,680 respondents, 21 features). The demo scenario: the model is rolled out to a new clinic whose patients are older and heavier than the national population, and the system has to notice.

```mermaid
flowchart LR
    subgraph offline["Offline (once)"]
        TRAIN["train.py<br/>XGBoost + baseline stats"]
    end

    CLIENT["Client / traffic script"] -->|"POST /predict"| APIGW["API Gateway"]
    APIGW --> INF["Inference Lambda<br/>(Docker, ARM64)"]
    TRAIN --> S3[("S3<br/>models/vN/<br/>data/ labels/")]
    S3 --> INF
    SSM["SSM Parameter<br/>current model version"] --> INF
    INF -->|"put_item"| DDB[("DynamoDB<br/>predictions")]
    INF -->|"JSON log lines"| LOGS["CloudWatch Logs"]
    LOGS -->|"metric filters"| CW["CloudWatch Metrics"]

    SCHED["EventBridge<br/>every 5 min"] --> DRIFT["Drift Lambda<br/>PSI per feature"]
    DDB -->|"Query recent"| DRIFT
    S3 -->|"baseline_stats.json"| DRIFT
    DRIFT -->|"DriftScore"| CW
    CW --> ALARM{{"Drift alarm<br/>max PSI over 0.25"}}
    ALARM -->|"state change event"| RULE["EventBridge rule"]
    RULE --> RETRAIN["Retrain Lambda<br/>champion vs challenger"]
    S3 --> RETRAIN
    RETRAIN -->|"models/vN+1/"| S3
    RETRAIN -->|"promote"| SSM
```

## How it works

1. **Train offline.** [`training/train.py`](training/train.py) trains an XGBoost classifier and saves three artifacts: the model (XGBoost's native JSON format), `baseline_stats.json` (the training distribution of every feature, used later for drift), and test metrics. CDK uploads them to `s3://…/models/v1/`.
2. **Serve.** `POST /predict` with a patient's 21 features goes through API Gateway to a containerized Lambda. It reads which model version to serve from an SSM parameter, caches the model between requests, validates the input, and returns a probability.
3. **Log.** Every prediction is written to DynamoDB and printed as one JSON log line. CloudWatch metric filters turn those lines into latency, request-count, and positive-rate metrics without adding API calls to the request path.
4. **Detect drift.** Every 5 minutes a Lambda Queries the last 15 minutes of predictions and computes the **Population Stability Index (PSI)** of each feature against the training baseline. The largest value is published as `DriftScore`, and an alarm fires above 0.25.
5. **Retrain.** The alarm's state change triggers a retraining Lambda through EventBridge. It trains a challenger on the original data plus newly labeled recent patients, compares it with the current model on held-out recent data, and promotes it (writes `models/v2/` and flips the SSM pointer) only if it isn't worse. The inference Lambda switches to the new version within 60 seconds.

## Results

### Model
| | Value |
|---|---|
| Test ROC-AUC | **0.827** |
| Accuracy | 0.721 (vs. 0.861 for always predicting "not diabetic") |
| Model size | 281 KB |

Accuracy is deliberately not the target metric: only 14% of respondents are diabetic, so a model that never flags anyone scores 86% while being useless. The model uses `scale_pos_weight` to pay attention to the minority class and is judged on ROC-AUC.

**Tuning** ([`training/tune.py`](training/tune.py)): a 20-candidate random search with 3-fold cross-validation on the training split only (the test set is used once, at the end).

| Model | CV ROC-AUC |
|---|---|
| Logistic regression baseline | 0.8232 |
| XGBoost, initial settings | 0.8283 |
| XGBoost, best of search | 0.8311 |
| **XGBoost, chosen** | **0.8306** |

The top five candidates were within 0.0005 of each other, so these features have hit a plateau. I picked the **smallest** model that was statistically tied with the best: 140 trees instead of 692, which made the model file 3.6× smaller (faster cold starts, faster retraining) with no measurable loss.

### Drift detection
DriftScore as the share of "new clinic" patients (age 60+, BMI ≥ 30) in the traffic grows, 300 real held-out patients each:

| New-clinic share | 0% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|
| DriftScore (max PSI) | 0.06 | 0.08 | 0.14 | **0.45 → alarm** | 5.2 |

On the deployed system, 300 normal patients scored **0.048**. Adding 300 new-clinic patients raised it to **0.46**, with BMI (0.46) and Age (0.34) flagged, and the alarm went from OK to ALARM about two minutes later. The model's predicted-positive rate rose from 38% to 88%, so the drift shows up in the predictions as well as the inputs.

### The full loop, end to end on AWS
2,000 new-clinic patients sent to the live API, with their labels uploaded to S3. Nothing was triggered by hand after that:

| Since traffic ended | Event |
|---|---|
| +2 min 19 s | Scheduled drift check: DriftScore 5.22 (BMI, Age, HighBP) → alarm goes to **ALARM** |
| +2 min 47 s | EventBridge starts the retraining Lambda; it trains, compares and **promotes v2** (25 s run) |
| +2 min 52 s | `/predict` responds with `"model_version": "v2"` |
| +7 min 10 s | Drift measured against v2's baseline → alarm back to **OK** |

In demo mode (1-minute checks), the scripted rehearsal with `scripts/demo.py` runs the whole loop in about 7½ minutes:

| Demo time | Event |
|---|---|
| 0:50 | 300 normal patients: DriftScore 0.057, alarm stays OK |
| 1:15 | 600 new-clinic patients sent: DriftScore 0.934 (BMI, Age) |
| 2:23 | Alarm goes to **ALARM** (68 s after the clinic traffic ended) |
| 2:29 | **v2 promoted** and served by `/predict` |
| 2:42 | 300 *fresh* clinic patients against v2's baseline: DriftScore 0.180, below the threshold |
| 7:23 | Alarm back to **OK** once the older traffic leaves the 5-minute window |

### Retraining
On 500 held-out new-clinic patients, the challenger scored ROC-AUC **0.727** against the original model's **0.725** (+0.002), so it was promoted, but the gain is within noise: retraining did **not** make the model meaningfully more accurate. That's expected here. The new clinic is a shift *within* the range the training data already covered (it had tens of thousands of older, high-BMI patients), so 1,500 more barely change what the model learns. In this scenario, retraining re-validates the model on the new population and resets the drift baseline, so monitoring stays meaningful instead of alarming forever. The champion/challenger check is what would stop a worse model from going live. Older versions stay in S3, so rolling back is one parameter change.

### Latency
Warm predictions take about 2 ms inside Lambda (~0.2–0.3 s round trip through API Gateway). A cold start takes about 8 s, mostly loading the container image and importing XGBoost, NumPy and SciPy.

## Design decisions

- **PSI for drift.** It works the same way for continuous features (quantile bins) and categorical ones (category frequencies), and has well-known thresholds (< 0.1 stable, 0.1–0.25 moderate, > 0.25 major). Empty bins are floored at 1e-4 so `ln(actual / expected)` never divides by zero. Bins are open-ended (±∞), so out-of-range values land in the outer bins and are counted rather than silently dropped.
- **DynamoDB keys built around the only read pattern.** The drift check always asks for "everything in the last N minutes", so the partition key is an hour bucket (`time_bucket = "2026-12-03T22"`) and the sort key is `ISO timestamp#uuid`. A window is one or two `Query` calls with `ts_id >= window_start`, never a `Scan`. A TTL attribute expires old predictions automatically.
- **SSM parameter as the model pointer.** Model versions live side by side in S3 (`models/v1/`, `models/v2/`); a single parameter says which one is live. Promotion and rollback are one `put_parameter` call. The inference Lambda re-checks it at most every 60 s, which trades a short switch-over delay for not calling SSM on every request.
- **EventBridge rule instead of an alarm action.** An alarm action pointing at the retraining Lambda would make the monitoring and retraining stacks reference each other, which is a circular dependency. Matching CloudWatch's "Alarm State Change" event keeps the dependency one-way. Like alarm actions, it fires only on transitions, so one drift episode triggers one retrain.
- **Docker where it's needed, zip where it isn't.** XGBoost, pandas and scikit-learn are past Lambda's 250 MB zip limit, so inference and retraining are container images. The CPU-only `xgboost-cpu` wheel avoids a 200 MB GPU library Lambda can't use. The drift Lambda needs only the standard library, so it's a plain zip function: no image to push, and fast cold starts.
- **One copy of the training code.** The retraining image is built from the project root so it can include `training/train.py`. Local training and automated retraining share the same parameters, training function, and baseline format.
- **A logging failure doesn't fail the prediction.** If the DynamoDB write fails, the API still returns the prediction and logs the error, which feeds a `PredictionLogErrors` metric.
- **Minimum sample size.** Windows with fewer than 200 predictions report DriftScore 0 ("no evidence of drift") rather than a noisy PSI, so low traffic can't trigger a false alarm. An earlier version published nothing in that case, which left the alarm stuck in ALARM for 15+ minutes: when the newest datapoints are missing, CloudWatch keeps evaluating the last one it has.

## Project layout

```
app.py                      CDK app: creates the stacks and passes resources between them
final/
  storage_stack.py          S3 model bucket, SSM model pointer, DynamoDB predictions table
  inference_stack.py        Inference Lambda, REST API, metric filters
  config.py                 Timing presets: normal (5-min checks) and demo (1-min checks)
  monitoring_stack.py       Drift Lambda, scheduled check, drift alarm
  retraining_stack.py       Retraining Lambda, EventBridge rule on the alarm
  dashboard_stack.py        CloudWatch dashboard: drift, per-feature PSI, model version, latency
lambda/
  inference/                Docker image: XGBoost prediction + logging
  drift/                    Zip function: PSI in pure Python
  retrain/                  Docker image: champion vs challenger retraining
training/
  train.py                  Train the model, write the baseline and metrics
  tune.py                   Hyperparameter search (cross-validation on the training split)
scripts/
  demo.py                   Live demo driver: normal -> clinic -> alarm -> retrain -> recovery
  reset_demo.py             Put the system back to v1 with the alarm OK before each run
  send_traffic.py           Send real held-out patients, normal or drifted
  aws_resources.py          Look up deployed resource names from CloudFormation
```

## Running it

**Prerequisites:** an AWS account with the CDK bootstrapped, AWS CDK v2, Python 3.13+, and Docker. The Lambdas run on ARM64; on an x86 machine Docker builds them through emulation. New AWS accounts can run only 10 Lambda executions at once, so the traffic script defaults to 5 parallel requests (API Gateway reports a throttled Lambda as HTTP 500).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r training/requirements.txt

# 1. Train (downloads the dataset from UCI, ~1 minute)
python training/train.py

# 2. Deploy all stacks
cdk deploy --all

# 3. Send traffic (use the PredictUrl printed by the deploy)
python scripts/send_traffic.py --url <PredictUrl> --mode normal --n 300
python scripts/send_traffic.py --url <PredictUrl> --mode drifted --n 300 --fraction 1.0 --labels-out drifted.csv

# 4. Give retraining its labeled data, then run a drift check without waiting for the schedule
aws s3 cp drifted.csv s3://<model-bucket>/labels/
aws lambda invoke --function-name <DriftFunctionName> --payload '{"window_minutes": 5}' \
    --cli-binary-format raw-in-base64-out out.json && cat out.json
```

A single prediction:

```bash
curl -X POST <PredictUrl> -d '{"HighBP":1,"HighChol":1,"CholCheck":1,"BMI":38,"Smoker":1,"Stroke":0,
  "HeartDiseaseorAttack":0,"PhysActivity":0,"Fruits":0,"Veggies":1,"HvyAlcoholConsump":0,
  "AnyHealthcare":1,"NoDocbcCost":0,"GenHlth":4,"MentHlth":5,"PhysHlth":10,"DiffWalk":1,
  "Sex":1,"Age":11,"Education":4,"Income":3}'
# {"probability": 0.9186, "prediction": 1, "model_version": "v1", "prediction_id": "..."}
```

### Demo mode

The normal deployment checks drift every 5 minutes over a 15-minute window. For a live demo, deploy with 1-minute checks, a 5-minute window and a 15-second model cache, then run the scripted loop:

```bash
cdk deploy --all -c demo=true
python scripts/reset_demo.py --yes --wait     # pointer back to v1, labels cleared, alarm OK
python scripts/demo.py --fast                 # pauses for Enter between phases
```

`demo.py` runs five phases, using three non-overlapping batches of held-out patients: normal traffic, the new clinic (with its labels uploaded), automatic retraining, fresh clinic patients checked against the new baseline, and alarm recovery. `--no-pause` runs it straight through for rehearsals. The `DashboardUrl` output opens the CloudWatch dashboard that shows the same loop.

**Tear down:** `cdk destroy --all`. Buckets, tables and log groups are set to be deleted with their stacks. The API has no authentication, so don't leave it running unattended.

## Limitations

- **The drift is simulated.** "New clinic" traffic is real CDC respondents, but chosen by a filter (age 60+, BMI ≥ 30). Real drift is usually gradual and less clean.
- **Labels arrive by upload.** In practice, outcomes come back weeks later from health records. Here a labeled batch is uploaded to S3 to stand in for that.
- **The predicted-positive rate is inflated by design.** `scale_pos_weight` makes the model flag about 36% of patients when 14% are diabetic. It ranks risk well (AUC), but its probabilities aren't calibrated, so they shouldn't be read as literal risk percentages.
- **Not a medical tool.** It's a demonstration of MLOps infrastructure built on public survey data.
- **Planned:** a CloudWatch dashboard, and a scheduled traffic driver for unattended demos.

## Data

[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) (UCI Machine Learning Repository, id 891), derived from the CDC's 2015 Behavioral Risk Factor Surveillance System survey. Public and de-identified. Licensed CC BY 4.0.

---

*Final project for CS 6620 (Fundamentals of Cloud Computing).*
