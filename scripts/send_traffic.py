"""
Send real CDC patients to the live API, as normal or drifted traffic (local testing tool).

  normal   random patients from the TEST split (rows the model never trained on)
  drifted  only older, higher-BMI patients (Age group >= 9, i.e. 60+, and BMI >= 30):
           "the model is rolled out to a clinic with a different population"

Usage (from the project root, venv active):
  python scripts/send_traffic.py --url <PredictUrl> --mode normal  --n 300
  python scripts/send_traffic.py --url <PredictUrl> --mode drifted --n 300 --fraction 0.5
  python scripts/send_traffic.py --url <PredictUrl> --mode drifted --n 300 --labels-out drifted.csv

--labels-out saves the sent rows WITH their true labels (what retraining will learn from).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from train import OUTPUT_DIR, RANDOM_STATE, TEST_SIZE, load_data  # noqa: E402

CACHE = OUTPUT_DIR / "cdc_test_split.csv"   # gitignored; avoids re-downloading every run
TARGET = "Diabetes_binary"


def test_split() -> pd.DataFrame:
    """The same test rows train.py held out, with labels, cached locally."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    X, y = load_data()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    df = X_test.assign(**{TARGET: y_test}).reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def sample(df: pd.DataFrame, mode: str, n: int, seed: int, fraction: float = 1.0) -> pd.DataFrame:
    """drifted: `fraction` of the patients come from the new clinic, the rest are normal."""
    if mode == "normal":
        return df.sample(n=n, random_state=seed)
    clinic = df[(df["Age"] >= 9) & (df["BMI"] >= 30)]
    n_clinic = round(n * fraction)
    return pd.concat([
        clinic.sample(n=n_clinic, random_state=seed, replace=len(clinic) < n_clinic),
        df.sample(n=n - n_clinic, random_state=seed),
    ]).sample(frac=1, random_state=seed)   # shuffle so the two groups interleave


RETRYABLE = {429, 500, 502, 503, 504}   # API Gateway reports a throttled Lambda as 500


def post(url: str, features: dict, attempts: int = 5) -> dict | None:
    """POST one patient; retry throttling/transient errors with exponential backoff."""
    req = urllib.request.Request(
        url, data=json.dumps(features).encode(), headers={"Content-Type": "application/json"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE:
                raise
        except urllib.error.URLError:
            pass
        time.sleep(0.5 * 2 ** attempt)   # 0.5, 1, 2, 4 s
    return None


def describe(rows: pd.DataFrame) -> str:
    return (f"mean Age group {rows['Age'].mean():.1f}, mean BMI {rows['BMI'].mean():.1f}, "
            f"true diabetes rate {rows[TARGET].mean():.2f}")


@dataclass
class SendSummary:
    ok: int
    failed: int
    seconds: float
    positive_rate: float
    versions: list

    def __str__(self) -> str:
        return (f"{self.ok} ok, {self.failed} failed after retries, {self.seconds:.0f}s, "
                f"predicted-positive rate {self.positive_rate:.2f}, model {self.versions}")


def send_rows(url: str, rows: pd.DataFrame, workers: int = 5) -> SendSummary:
    """POST every row (labels column dropped) in parallel; used by main() and demo.py."""
    features = rows.drop(columns=[TARGET]).to_dict(orient="records")
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda f: post(url, f), features))
    ok = [r for r in results if r is not None]
    return SendSummary(
        ok=len(ok),
        failed=len(results) - len(ok),
        seconds=time.time() - start,
        positive_rate=sum(r["prediction"] for r in ok) / len(ok) if ok else 0.0,
        versions=sorted({r["model_version"] for r in ok}),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="PredictUrl output of MlopsInferenceStack")
    parser.add_argument("--mode", choices=["normal", "drifted"], default="normal")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="drifted mode: share of patients from the new clinic (0-1)")
    parser.add_argument("--seed", type=int, default=0)
    # Keep below the account's Lambda concurrency limit (10 on new accounts).
    parser.add_argument("--workers", type=int, default=5, help="parallel requests")
    parser.add_argument("--labels-out", help="CSV path for the sent rows + true labels")
    args = parser.parse_args()

    rows = sample(test_split(), args.mode, args.n, args.seed, args.fraction)
    print(f"Sending {len(rows)} {args.mode} patients ({describe(rows)})")
    summary = send_rows(args.url, rows, args.workers)
    print(summary)
    if summary.ok == 0:
        sys.exit("All requests failed")

    if args.labels_out:
        rows.to_csv(args.labels_out, index=False)
        print(f"Saved rows + labels to {args.labels_out}")


if __name__ == "__main__":
    main()
