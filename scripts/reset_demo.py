"""
Put the deployed system back to its starting state before a demo or rehearsal.

  1. Point the inference lambda back at v1 (SSM parameter).
  2. Delete generated model versions (models/v2/, v3/, ...) and uploaded labels (labels/).
     models/v1/ and data/ (deployed by CDK) are never touched.
  3. With --wait: wait until no predictions are left in the drift window and the
     alarm is OK, so the next drifted traffic causes a fresh OK -> ALARM transition.

Usage (project root, venv active):
  python scripts/reset_demo.py            # shows what it would do, asks to confirm
  python scripts/reset_demo.py --yes --wait
"""

import argparse
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import boto3
from boto3.dynamodb.conditions import Key

from aws_resources import REGION, find_resources

s3 = boto3.client("s3", region_name=REGION)
ssm = boto3.client("ssm", region_name=REGION)
cloudwatch = boto3.client("cloudwatch", region_name=REGION)
lambda_client = boto3.client("lambda", region_name=REGION)
dynamodb = boto3.resource("dynamodb", region_name=REGION)


def keys_to_delete(bucket: str) -> list:
    """Objects under models/vN/ with N >= 2, plus everything under labels/."""
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            m = re.match(r"models/v(\d+)/", key)
            if (m and int(m.group(1)) >= 2) or key.startswith("labels/"):
                keys.append(key)
    return keys


def last_prediction_time(table_name: str) -> datetime | None:
    """Newest ts_id in the current or previous hour bucket (one Query each, newest first)."""
    table = dynamodb.Table(table_name)
    now = datetime.now(timezone.utc)
    for hour in (now, now - timedelta(hours=1)):
        resp = table.query(
            KeyConditionExpression=Key("time_bucket").eq(hour.strftime("%Y-%m-%dT%H")),
            ScanIndexForward=False,   # newest first
            Limit=1,
            ProjectionExpression="ts_id",
        )
        if resp["Items"]:
            ts = resp["Items"][0]["ts_id"].split("#")[0]
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return None


def alarm_state(alarm: str) -> str:
    return cloudwatch.describe_alarms(AlarmNames=[alarm])["MetricAlarms"][0]["StateValue"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--wait", action="store_true",
                        help="wait until the drift window is empty and the alarm is OK")
    args = parser.parse_args()

    res = find_resources()
    pointer = ssm.get_parameter(Name=res.model_version_param)["Parameter"]["Value"]
    keys = keys_to_delete(res.bucket)

    print(f"Model pointer: {pointer} -> v1")
    print(f"Objects to delete ({len(keys)}):")
    for k in keys:
        print(f"  s3://{res.bucket}/{k}")
    if pointer == "v1" and not keys:
        print("Nothing to reset.")
    elif not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")
    else:
        ssm.put_parameter(Name=res.model_version_param, Value="v1", Overwrite=True)
        for i in range(0, len(keys), 1000):   # delete_objects takes up to 1000 keys
            s3.delete_objects(Bucket=res.bucket, Delete={
                "Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
        print("Reset done. Inference switches back to v1 within its cache TTL.")

    if not args.wait:
        print(f"Alarm is {alarm_state(res.drift_alarm)}.")
        return

    env = lambda_client.get_function_configuration(
        FunctionName=res.drift_function)["Environment"]["Variables"]
    window = timedelta(minutes=int(env["WINDOW_MINUTES"]))
    last = last_prediction_time(res.predictions_table)
    if last:
        clear_at = last + window
        wait_s = (clear_at - datetime.now(timezone.utc)).total_seconds()
        if wait_s > 0:
            print(f"Last prediction at {last:%H:%M:%S} UTC; drift window "
                  f"({window.seconds // 60} min) empties in {wait_s / 60:.1f} min...")
            time.sleep(wait_s + 5)

    # Run one drift check now (instead of waiting for the schedule): with an empty window
    # it reports DriftScore 0, which moves the alarm to OK on its next evaluation.
    lambda_client.invoke(FunctionName=res.drift_function, Payload=b"{}")
    print("Waiting for the alarm to be OK", end="", flush=True)
    for _ in range(60):
        if alarm_state(res.drift_alarm) == "OK":
            print(" -> OK. Ready for the demo.")
            return
        print(".", end="", flush=True)
        time.sleep(10)
    sys.exit(f"\nAlarm is still {alarm_state(res.drift_alarm)} after 10 min; check the drift logs.")


if __name__ == "__main__":
    main()
