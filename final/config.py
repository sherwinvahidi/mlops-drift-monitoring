"""Timing settings, chosen at deploy time:  cdk deploy --all -c demo=true"""

from dataclasses import dataclass

import aws_cdk as cdk


@dataclass(frozen=True)
class Timing:
    check_every_minutes: int       # drift check schedule (and alarm period)
    window_minutes: int            # how much recent traffic each drift check looks at
    model_cache_ttl_seconds: int   # how often inference re-reads the model pointer


# Realistic: fewer Lambda runs, more data per check.
NORMAL = Timing(check_every_minutes=5, window_minutes=15, model_cache_ttl_seconds=60)
# Live demo: the whole drift -> retrain -> recover loop fits in a few minutes.
DEMO = Timing(check_every_minutes=1, window_minutes=5, model_cache_ttl_seconds=15)


def timing_from_context(app: cdk.App) -> Timing:
    return DEMO if str(app.node.try_get_context("demo")).lower() == "true" else NORMAL
