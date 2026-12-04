"""
Live demo driver: normal traffic -> new clinic arrives -> drift alarm -> automatic
retraining -> v2 serves -> fresh clinic patients look normal again.

Deploy in demo mode first (1-min checks):   cdk deploy --all -c demo=true
Reset before every run:                     python scripts/reset_demo.py --yes --wait
Run:                                        python scripts/demo.py
         --fast       run the drift check right after sending traffic (the schedule
                      would run it within a minute anyway)
         --no-pause   don't wait for Enter between phases (rehearsals, recordings)

All traffic is real CDC respondents from the held-out test split. "New clinic" patients
are those in age group 9+ (60 and over) with BMI >= 30. The batches never overlap.
"""

import argparse
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone

import boto3
import pandas as pd

from aws_resources import REGION, find_resources
from send_traffic import TARGET, describe, send_rows, test_split

s3 = boto3.client("s3", region_name=REGION)
ssm = boto3.client("ssm", region_name=REGION)
cloudwatch = boto3.client("cloudwatch", region_name=REGION)
lambda_client = boto3.client("lambda", region_name=REGION)

NORMAL_N = 300
CLINIC_N = 600        # labeled batch: retraining needs >= 500 labeled rows
FRESH_CLINIC_N = 300
SEED = 2026

START = time.time()


def say(msg: str = "") -> None:
    print(f"[{time.time() - START:6.0f}s] {msg}" if msg else "", flush=True)


def phase(title: str, pause: bool) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    if pause:
        input("Press Enter to continue... ")


def wait_for(description: str, check, timeout_s: int = 600, every_s: int = 5):
    """Poll check() until it returns something truthy; fail loudly on timeout."""
    say(f"Waiting for {description}...")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        value = check()
        if value:
            return value
        time.sleep(every_s)
    sys.exit(f"Timed out after {timeout_s}s waiting for {description}. Check CloudWatch logs.")


def alarm_state(res) -> str:
    return cloudwatch.describe_alarms(AlarmNames=[res.drift_alarm])["MetricAlarms"][0]["StateValue"]


def pointer(res) -> str:
    return ssm.get_parameter(Name=res.model_version_param)["Parameter"]["Value"]


def drift_check(res, window_minutes: int) -> dict:
    resp = lambda_client.invoke(FunctionName=res.drift_function,
                                Payload=json.dumps({"window_minutes": window_minutes}).encode())
    return json.loads(resp["Payload"].read())


def show_drift(result: dict) -> None:
    if result.get("status") != "checked":
        say(f"Drift check: {result}")
        return
    flag = "ABOVE" if result["drift_score"] > 0.25 else "below"
    say(f"DriftScore {result['drift_score']:.3f} ({flag} the 0.25 threshold), "
        f"baseline {result['baseline_version']}, {result['samples']} predictions")
    say(f"  top features: {result['top_features']}")
    if result["drifted_features"]:
        say(f"  drifted: {result['drifted_features']}")


def served_version(res) -> str | None:
    """Model version /predict answers with right now (one cheap request)."""
    patient = test_split().drop(columns=[TARGET]).iloc[0].to_dict()
    req = urllib.request.Request(res.predict_url, data=json.dumps(patient).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["model_version"]
    except Exception:   # noqa: BLE001 - a failed probe just means "ask again"
        return None


def batches() -> tuple:
    """Three non-overlapping batches of real held-out patients."""
    df = test_split()
    clinic_pool = df[(df["Age"] >= 9) & (df["BMI"] >= 30)]
    clinic = clinic_pool.sample(n=CLINIC_N, random_state=SEED)
    fresh = clinic_pool.drop(clinic.index).sample(n=FRESH_CLINIC_N, random_state=SEED)
    normal = df.drop(clinic.index).drop(fresh.index).sample(n=NORMAL_N, random_state=SEED)
    return normal, clinic, fresh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="trigger drift checks immediately")
    parser.add_argument("--no-pause", action="store_true", help="don't wait for Enter")
    args = parser.parse_args()
    pause = not args.no_pause

    # ---- Preflight -----------------------------------------------------------------
    res = find_resources()
    say(f"Dashboard: {res.dashboard_url}")
    if pointer(res) != "v1" or alarm_state(res) != "OK":
        sys.exit(f"Not in the starting state (pointer {pointer(res)}, alarm {alarm_state(res)}). "
                 "Run: python scripts/reset_demo.py --yes --wait")
    normal, clinic, fresh = batches()
    say("Warming up the inference and retraining lambdas (avoids cold starts on stage)...")
    served_version(res)
    lambda_client.invoke(FunctionName=res.retrain_function, Payload=b"{}")  # no-op: not an alarm
    say(f"Ready. Model v1 is serving; alarm is OK.")

    # ---- 1. Normal traffic -----------------------------------------------------------
    phase(f"1. Normal traffic: {NORMAL_N} random patients", pause)
    say(f"Sending ({describe(normal)})")
    say(str(send_rows(res.predict_url, normal)))
    say("Running a drift check on that traffic:")
    show_drift(drift_check(res, window_minutes=2))

    # ---- 2. The new clinic -----------------------------------------------------------
    phase(f"2. Model rolled out to a new clinic: {CLINIC_N} patients aged 60+ with BMI >= 30", pause)
    key = f"labels/clinic_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.csv"
    s3.put_object(Bucket=res.bucket, Key=key, Body=clinic.to_csv(index=False).encode())
    say(f"Clinic outcomes (true labels) uploaded to s3://.../{key} for retraining to use")
    say(f"Sending ({describe(clinic)})")
    sent_at = time.time()
    say(str(send_rows(res.predict_url, clinic)))
    if args.fast:
        say("Running the drift check now instead of waiting for the schedule:")
        show_drift(drift_check(res, window_minutes=5))
    wait_for("the drift alarm (scheduled check -> CloudWatch alarm)",
             lambda: alarm_state(res) == "ALARM")
    say(f"ALARM, {time.time() - sent_at:.0f}s after the clinic traffic finished sending")

    # ---- 3. Automatic retraining -------------------------------------------------------
    phase("3. Alarm -> EventBridge -> retraining lambda (champion vs challenger)", pause)
    new_version = wait_for("retraining to promote a new version",
                           lambda: (v := pointer(res)) != "v1" and v)
    metrics = json.loads(s3.get_object(Bucket=res.bucket,
                                       Key=f"models/{new_version}/metrics.json")["Body"].read())
    say(f"Promoted {new_version}: trained on {metrics['training_rows']:,} rows "
        f"({metrics['new_labeled_rows']} new clinic patients)")
    say(f"  held-out clinic patients ({metrics['holdout_rows']}): "
        f"champion {metrics['champion_version']} AUC {metrics['champion_holdout_auc']:.3f}, "
        f"challenger AUC {metrics['challenger_holdout_auc']:.3f}")
    wait_for(f"/predict to serve {new_version}", lambda: served_version(res) == new_version)
    say(f"/predict now answers with {new_version}")

    # ---- 4. Fresh clinic patients against the new baseline ---------------------------
    phase(f"4. {FRESH_CLINIC_N} more clinic patients (never seen before), checked against "
          f"{new_version}'s baseline", pause)
    say(f"Sending ({describe(fresh)})")
    say(str(send_rows(res.predict_url, fresh)))
    show_drift(drift_check(res, window_minutes=1))

    # ---- 5. Recovery -------------------------------------------------------------------
    phase("5. Alarm recovers once the window holds only clinic-like traffic", pause)
    wait_for("the alarm to return to OK", lambda: alarm_state(res) == "OK", timeout_s=900)
    say(f"Alarm OK. Total demo time {time.time() - START:.0f}s. "
        "Reset for the next run: python scripts/reset_demo.py --yes --wait")


if __name__ == "__main__":
    main()
