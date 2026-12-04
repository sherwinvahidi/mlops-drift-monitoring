#!/usr/bin/env python3
import aws_cdk as cdk

from final.config import timing_from_context
from final.dashboard_stack import DashboardStack
from final.inference_stack import InferenceStack
from final.monitoring_stack import MonitoringStack
from final.retraining_stack import RetrainingStack
from final.storage_stack import StorageStack

# "Mlops" prefix: this account already has a DriverStack from an earlier assignment.
env = cdk.Environment(region="us-east-2")

app = cdk.App()
timing = timing_from_context(app)   # cdk deploy --all -c demo=true  -> faster clock

storage = StorageStack(app, "MlopsStorageStack", env=env)

inference = InferenceStack(
    app,
    "MlopsInferenceStack",
    bucket=storage.bucket,
    model_version_param=storage.model_version_param,
    predictions_table=storage.predictions_table,
    timing=timing,
    env=env,
)

monitoring = MonitoringStack(
    app,
    "MlopsMonitoringStack",
    bucket=storage.bucket,
    model_version_param=storage.model_version_param,
    predictions_table=storage.predictions_table,
    timing=timing,
    env=env,
)

retraining = RetrainingStack(
    app,
    "MlopsRetrainingStack",
    bucket=storage.bucket,
    model_version_param=storage.model_version_param,
    drift_alarm=monitoring.drift_alarm,
    env=env,
)

DashboardStack(
    app,
    "MlopsDashboardStack",
    inference=inference,
    monitoring=monitoring,
    retraining=retraining,
    timing=timing,
    env=env,
)

app.synth()
