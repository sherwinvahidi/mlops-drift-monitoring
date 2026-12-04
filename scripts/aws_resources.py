"""Find the deployed resources from CloudFormation, so scripts never hardcode names."""

from dataclasses import dataclass

import boto3

REGION = "us-east-2"


@dataclass
class Resources:
    bucket: str
    model_version_param: str
    predictions_table: str
    drift_function: str
    drift_alarm: str
    retrain_function: str
    predict_url: str
    dashboard_url: str


def _outputs(cfn, stack: str) -> dict:
    stack_info = cfn.describe_stacks(StackName=stack)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in stack_info.get("Outputs", [])}


def _physical_id(cfn, stack: str, resource_type: str) -> str:
    resources = cfn.describe_stack_resources(StackName=stack)["StackResources"]
    matches = [r["PhysicalResourceId"] for r in resources if r["ResourceType"] == resource_type]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {resource_type} in {stack}, found {len(matches)}")
    return matches[0]


def find_resources() -> Resources:
    cfn = boto3.client("cloudformation", region_name=REGION)
    inference = _outputs(cfn, "MlopsInferenceStack")
    monitoring = _outputs(cfn, "MlopsMonitoringStack")
    retraining = _outputs(cfn, "MlopsRetrainingStack")
    dashboard = _outputs(cfn, "MlopsDashboardStack")
    return Resources(
        bucket=_physical_id(cfn, "MlopsStorageStack", "AWS::S3::Bucket"),
        model_version_param=_physical_id(cfn, "MlopsStorageStack", "AWS::SSM::Parameter"),
        predictions_table=_physical_id(cfn, "MlopsStorageStack", "AWS::DynamoDB::Table"),
        drift_function=monitoring["DriftFunctionName"],
        drift_alarm=monitoring["DriftAlarmName"],
        retrain_function=retraining["RetrainFunctionName"],
        predict_url=next(v for k, v in inference.items() if k.startswith("PredictUrl")),
        dashboard_url=next(v for k, v in dashboard.items() if k.startswith("DashboardUrl")),
    )
