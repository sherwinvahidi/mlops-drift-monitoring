"""
Retraining lambda: triggered by EventBridge when the drift alarm enters ALARM.

1. Load the original training split (s3://bucket/data/train.csv) and all labeled
   recent patients (s3://bucket/labels/*.csv, uploaded by the driver).
2. Hold out 25% of the labeled rows. Train a CHALLENGER on original + the other 75%.
3. Compare challenger vs the current CHAMPION on that holdout (the new population).
4. Write models/vN/ (model, baseline, metrics). If the challenger is not worse,
   flip the SSM pointer to vN; the inference lambda picks it up within 60 s.

The new baseline describes the labeled recent patients (the population the model now
serves), so drift is measured against what v2 was validated on.

Manual test: invoke with {"force": true}.
"""

import io
import json
import os
import re

import boto3
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# training/train.py, copied into the image: same params, training code and baseline format.
from train import RANDOM_STATE, TARGET, compute_baseline, train_model

s3 = boto3.client("s3")
ssm = boto3.client("ssm")

LABELS_PREFIX = "labels/"
HOLDOUT_SIZE = 0.25
# Promote unless the challenger is clearly worse. Both are scored on the same few hundred
# rows, so differences of ~0.01 AUC are within noise.
PROMOTE_TOLERANCE = 0.01


def read_csv(bucket: str, key: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=key)["Body"].read()))


def load_labels(bucket: str) -> pd.DataFrame:
    """Every labeled batch collected so far (cumulative: older batches stay useful)."""
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=LABELS_PREFIX):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".csv")]
    if not keys:
        return pd.DataFrame()
    return pd.concat([read_csv(bucket, k) for k in keys], ignore_index=True)


def next_version(bucket: str) -> str:
    """One more than the highest models/vN/ that exists (even unpromoted ones)."""
    resp = s3.list_objects_v2(Bucket=bucket, Prefix="models/", Delimiter="/")
    numbers = [int(m.group(1)) for p in resp.get("CommonPrefixes", [])
               if (m := re.fullmatch(r"models/v(\d+)/", p["Prefix"]))]
    return f"v{max(numbers, default=0) + 1}"


def load_champion(bucket: str, version: str) -> XGBClassifier:
    path = f"/tmp/champion-{version}.json"
    s3.download_file(bucket, f"models/{version}/model.json", path)
    model = XGBClassifier()
    model.load_model(path)
    return model


def put_json(bucket: str, key: str, data: dict) -> None:
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(data, indent=2).encode(),
                  ContentType="application/json")


def log(result: dict) -> dict:
    print(json.dumps({"event": "retrain", **result}))
    return result


def lambda_handler(event, context):
    event = event or {}
    state = event.get("detail", {}).get("state", {}).get("value")
    if state != "ALARM" and not event.get("force"):
        return log({"status": "skipped", "reason": f"alarm state is {state}"})

    bucket = os.environ["MODEL_BUCKET"]
    param = os.environ["MODEL_VERSION_PARAM"]
    min_labeled = int(os.environ["MIN_LABELED_ROWS"])

    labels = load_labels(bucket)
    if len(labels) < min_labeled:
        return log({"status": "skipped", "reason": "not enough labeled data",
                    "labeled_rows": len(labels), "min_labeled_rows": min_labeled})

    original = read_csv(bucket, "data/train.csv")
    features = [c for c in original.columns if c != TARGET]

    new_train, holdout = train_test_split(
        labels, test_size=HOLDOUT_SIZE, stratify=labels[TARGET], random_state=RANDOM_STATE
    )
    combined = pd.concat([original, new_train], ignore_index=True)

    # Challenger: same training code and params as v1, on original + new labeled rows.
    challenger = train_model(combined[features], combined[TARGET].values)

    champion_version = ssm.get_parameter(Name=param)["Parameter"]["Value"]
    champion = load_champion(bucket, champion_version)

    X_hold, y_hold = holdout[features], holdout[TARGET].values
    auc_champion = float(roc_auc_score(y_hold, champion.predict_proba(X_hold)[:, 1]))
    auc_challenger = float(roc_auc_score(y_hold, challenger.predict_proba(X_hold)[:, 1]))
    promote = auc_challenger >= auc_champion - PROMOTE_TOLERANCE

    # Baseline = the recent population (what this model now serves and was validated on).
    baseline = compute_baseline(new_train[features], challenger.predict_proba(new_train[features])[:, 1])
    baseline["_features"] = features

    version = next_version(bucket)
    model_path = "/tmp/challenger.json"
    challenger.save_model(model_path)
    s3.upload_file(model_path, bucket, f"models/{version}/model.json")
    put_json(bucket, f"models/{version}/baseline_stats.json", baseline)
    metrics = {
        "holdout_rows": len(holdout),
        "holdout_positive_rate": float(y_hold.mean()),
        "training_rows": len(combined),
        "new_labeled_rows": len(new_train),
        "champion_version": champion_version,
        "champion_holdout_auc": auc_champion,
        "challenger_holdout_auc": auc_challenger,
        "promoted": promote,
    }
    put_json(bucket, f"models/{version}/metrics.json", metrics)

    if promote:
        ssm.put_parameter(Name=param, Value=version, Overwrite=True)

    return log({"status": "promoted" if promote else "rejected", "version": version, **metrics})
