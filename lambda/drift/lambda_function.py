"""
Drift lambda: runs on an EventBridge schedule (every 5 min).

1. Query the predictions from the last WINDOW_MINUTES (Query on time buckets, never Scan).
2. Load baseline_stats.json for the model version currently being served.
3. Compute PSI (Population Stability Index) per feature, plus for the model's predictions.
4. Publish DriftScore (= max PSI) and per-feature PSI to CloudWatch. An alarm watches DriftScore.

Pure Python on purpose (no numpy): small zip deploy, fast cold start, no Docker push.

Manual test: invoke with {"window_minutes": 3} to look at only the most recent traffic.
"""

import json
import math
import os
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone

import boto3
from boto3.dynamodb.conditions import Key

dynamodb = boto3.resource("dynamodb")
s3 = boto3.client("s3")
ssm = boto3.client("ssm")
cloudwatch = boto3.client("cloudwatch")

EPSILON = 1e-4          # floor for empty bins: PSI takes ln(actual/expected)
PSI_DRIFTED = 0.25      # common rule of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 major


# ---- PSI ------------------------------------------------------------------------

def psi(expected: dict, actual: dict) -> float:
    """PSI = sum over bins of (a - e) * ln(a / e). Both dicts map bin -> proportion."""
    total = 0.0
    for b in set(expected) | set(actual):
        e = max(expected.get(b, 0.0), EPSILON)
        a = max(actual.get(b, 0.0), EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def bin_index(value: float, interior_edges: list) -> int:
    """Same bins as np.histogram in train.py: bin i is [edge_i, edge_i+1)."""
    return bisect_right(interior_edges, value)


def live_proportions(values: list, stats: dict) -> tuple:
    """Turn live values into (expected, actual) proportions with matching bin keys."""
    n = len(values)
    if stats["type"] == "continuous":
        # Outer edges are null (= -inf / +inf) in the JSON; only interior edges matter.
        interior = stats["bin_edges"][1:-1]
        counts = Counter(bin_index(v, interior) for v in values)
        expected = dict(enumerate(stats["proportions"]))
    else:
        # Same key format as train.py: str(int(v)). Unseen categories get EPSILON in psi().
        counts = Counter(str(int(v)) for v in values)
        expected = stats["proportions"]
    actual = {k: c / n for k, c in counts.items()}
    return expected, actual


# ---- Data access ----------------------------------------------------------------

def iso_ms(dt: datetime) -> str:
    """Same format as the inference lambda's ts_id prefix, so string comparison works."""
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def recent_predictions(window_minutes: int) -> list:
    """All items with ts_id in the last window_minutes (1-2 hour buckets)."""
    table = dynamodb.Table(os.environ["PREDICTIONS_TABLE"])
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=window_minutes)

    # Every hour bucket the window touches, e.g. 22:50-23:05 -> ["...T22", "...T23"].
    buckets, hour = [], start.replace(minute=0, second=0, microsecond=0)
    while hour <= now:
        buckets.append(hour.strftime("%Y-%m-%dT%H"))
        hour += timedelta(hours=1)

    items = []
    for bucket in buckets:
        kwargs = {
            "KeyConditionExpression": Key("time_bucket").eq(bucket) & Key("ts_id").gte(iso_ms(start)),
            "ProjectionExpression": "features, prediction",   # read only what PSI needs
        }
        while True:   # a Query returns at most 1 MB per page
            page = table.query(**kwargs)
            items.extend(page["Items"])
            if "LastEvaluatedKey" not in page:
                break
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return items


def load_baseline() -> tuple:
    """Baseline of the model version currently served (it changes after retraining)."""
    version = ssm.get_parameter(Name=os.environ["MODEL_VERSION_PARAM"])["Parameter"]["Value"]
    obj = s3.get_object(Bucket=os.environ["MODEL_BUCKET"], Key=f"models/{version}/baseline_stats.json")
    return version, json.loads(obj["Body"].read())


# ---- Handler --------------------------------------------------------------------

def compute_drift(items: list, baseline: dict) -> dict:
    """PSI per feature + for the predictions themselves. Pure function: easy to unit-test."""
    scores = {}
    for feature in baseline["_features"]:
        values = [float(item["features"][feature]) for item in items]
        expected, actual = live_proportions(values, baseline[feature])
        scores[feature] = psi(expected, actual)

    # Prediction drift: is the model flagging a different share of patients than in training?
    rate = baseline["_prediction"]["positive_rate"]
    live_rate = sum(int(item["prediction"]) for item in items) / len(items)
    scores["_prediction"] = psi({"0": 1 - rate, "1": rate}, {"0": 1 - live_rate, "1": live_rate})
    return scores


def lambda_handler(event, context):
    window = int((event or {}).get("window_minutes", os.environ["WINDOW_MINUTES"]))
    min_samples = int(os.environ["MIN_SAMPLES"])
    namespace = os.environ["METRIC_NAMESPACE"]

    items = recent_predictions(window)
    metrics = [{"MetricName": "DriftSampleSize", "Value": len(items), "Unit": "Count"}]

    # Too few predictions -> PSI is mostly noise, so report DriftScore = 0 ("no evidence
    # of drift"). Publishing nothing instead would leave the alarm stuck: when the newest
    # datapoints are missing, CloudWatch keeps evaluating the last one it has.
    if len(items) < min_samples:
        metrics.append({"MetricName": "DriftScore", "Value": 0.0})
        cloudwatch.put_metric_data(Namespace=namespace, MetricData=metrics)
        result = {"status": "skipped", "samples": len(items), "min_samples": min_samples}
        print(json.dumps({"event": "drift_check", **result}))
        return result

    version, baseline = load_baseline()
    scores = compute_drift(items, baseline)
    feature_scores = {f: s for f, s in scores.items() if not f.startswith("_")}
    drift_score = max(feature_scores.values())
    drifted = sorted((f for f, s in feature_scores.items() if s > PSI_DRIFTED),
                     key=lambda f: -feature_scores[f])

    metrics += [
        {"MetricName": "DriftScore", "Value": drift_score},
        {"MetricName": "DriftedFeatureCount", "Value": len(drifted), "Unit": "Count"},
        {"MetricName": "PredictionPSI", "Value": scores["_prediction"]},
    ]
    metrics += [
        {"MetricName": "FeaturePSI", "Dimensions": [{"Name": "Feature", "Value": f}], "Value": s}
        for f, s in feature_scores.items()
    ]
    cloudwatch.put_metric_data(Namespace=namespace, MetricData=metrics)

    top = sorted(feature_scores.items(), key=lambda kv: -kv[1])[:5]
    result = {
        "status": "checked",
        "samples": len(items),
        "window_minutes": window,
        "baseline_version": version,
        "drift_score": round(drift_score, 4),
        "prediction_psi": round(scores["_prediction"], 4),
        "drifted_features": drifted,
        "top_features": {f: round(s, 4) for f, s in top},
    }
    print(json.dumps({"event": "drift_check", **result}))
    return result
