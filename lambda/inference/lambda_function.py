"""
Inference lambda: POST /predict with one patient's 21 features as JSON.

Request body:   {"HighBP": 1, "BMI": 31, "Age": 9, ...}   (all 21 features)
Response body:  {"probability": 0.62, "prediction": 1, "model_version": "v1",
                 "prediction_id": "2026-12-03T22:41:07.123Z#9f3c..."}

Every prediction is (1) written to DynamoDB for the drift lambda and
(2) printed as one JSON log line, which CloudWatch metric filters turn into metrics.
"""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import boto3
import numpy as np
import xgboost as xgb

s3 = boto3.client("s3")
ssm = boto3.client("ssm")
dynamodb = boto3.resource("dynamodb")

THRESHOLD = 0.5

# Module-level cache: survives between invocations while the container stays warm.
_cache = {"version": None, "booster": None, "features": None, "checked_at": 0.0}


def is_local() -> bool:
    """Local `docker run` test: model from a file, no AWS calls."""
    return bool(os.environ.get("LOCAL_MODEL_PATH"))


def get_model() -> dict:
    """Return the cached model, re-checking the version pointer at most every TTL seconds."""
    if is_local():
        if _cache["booster"] is None:
            _load(os.environ["LOCAL_MODEL_PATH"], version="local")
        return _cache

    ttl = int(os.environ["MODEL_CACHE_TTL_SECONDS"])
    if _cache["booster"] is not None and time.time() - _cache["checked_at"] < ttl:
        return _cache

    version = ssm.get_parameter(Name=os.environ["MODEL_VERSION_PARAM"])["Parameter"]["Value"]
    _cache["checked_at"] = time.time()

    if version != _cache["version"]:
        path = f"/tmp/model-{version}.json"   # /tmp is the only writable dir in Lambda
        s3.download_file(os.environ["MODEL_BUCKET"], f"models/{version}/model.json", path)
        _load(path, version)
    return _cache


def _load(path: str, version: str) -> None:
    booster = xgb.Booster()
    booster.load_model(path)
    _cache.update(version=version, booster=booster, features=booster.feature_names)
    print(json.dumps({"event": "model_loaded", "model_version": version}))


def save_prediction(prediction_id: str, now: datetime, features: dict,
                    probability: float, prediction: int, version: str, latency_ms: float) -> None:
    """Write one item to the predictions table (keys explained in storage_stack.py)."""
    ttl_days = int(os.environ["PREDICTION_TTL_DAYS"])
    table = dynamodb.Table(os.environ["PREDICTIONS_TABLE"])
    table.put_item(Item={
        "time_bucket": now.strftime("%Y-%m-%dT%H"),
        "ts_id": prediction_id,
        # boto3 rejects Python floats for DynamoDB numbers -> Decimal.
        # Decimal(str(x)) avoids binary noise like Decimal(0.1) = 0.1000000000000000055...
        "features": {name: Decimal(str(value)) for name, value in features.items()},
        "probability": Decimal(str(probability)),
        "prediction": prediction,
        "model_version": version,
        "latency_ms": Decimal(str(latency_ms)),
        "expires_at": int(now.timestamp()) + ttl_days * 86400,
    })


def response(status: int, body: dict) -> dict:
    """API Gateway proxy-integration response format."""
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def lambda_handler(event, context):
    start = time.time()

    try:
        payload = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return response(400, {"error": "Body must be valid JSON"})
    if not isinstance(payload, dict):
        return response(400, {"error": "Body must be a JSON object of feature: value"})

    model = get_model()
    feature_names = model["features"]

    missing = [f for f in feature_names if f not in payload]
    if missing:
        return response(400, {"error": "Missing features", "missing": missing})

    try:
        features = {f: float(payload[f]) for f in feature_names}   # extra keys are ignored
    except (TypeError, ValueError):
        return response(400, {"error": "All feature values must be numbers"})

    # Column order comes from the model itself, so it always matches training.
    row = np.array([[features[f] for f in feature_names]])
    probability = float(model["booster"].predict(xgb.DMatrix(row, feature_names=feature_names))[0])
    prediction = int(probability >= THRESHOLD)
    latency_ms = round((time.time() - start) * 1000, 2)   # model latency, before the DB write

    now = datetime.now(timezone.utc)
    prediction_id = f"{now.isoformat(timespec='milliseconds').replace('+00:00', 'Z')}#{uuid.uuid4()}"

    # A logging failure must not cost the caller their prediction:
    # log the error (-> LoggingErrors metric) and still return 200.
    if not is_local():
        try:
            save_prediction(prediction_id, now, features, probability, prediction,
                            model["version"], latency_ms)
        except Exception as exc:   # noqa: BLE001 - any DB error is handled the same way
            print(json.dumps({"event": "prediction_log_failed", "error": repr(exc)}))

    # One JSON line per prediction -> CloudWatch metric filters (inference_stack.py).
    print(json.dumps({
        "event": "prediction",
        "model_version": model["version"],
        # Numeric copy for the ModelVersion metric ("v2" -> 2; "local" -> 0).
        "model_version_num": int(model["version"][1:]) if model["version"][1:].isdigit() else 0,
        "probability": probability,
        "prediction": prediction,
        "latency_ms": latency_ms,
    }))

    return response(200, {
        "probability": probability,
        "prediction": prediction,
        "model_version": model["version"],
        "prediction_id": prediction_id,
    })
