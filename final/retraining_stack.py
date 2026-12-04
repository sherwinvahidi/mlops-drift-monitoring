from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_ssm as ssm
from constructs import Construct

# The retrain image is built from the project root (to include training/train.py).
# Everything it doesn't need is excluded, so unrelated edits don't trigger a rebuild.
# .dockerignore rules: "*.md" matches the root only; "**/x" matches at any depth.
DOCKER_EXCLUDE = [
    ".git", ".venv", "cdk.out", "tests", "scripts", "final",
    "training/artifacts", "training/data", "training/tune.py",
    "lambda/inference", "lambda/drift",
    "**/__pycache__", "**/.DS_Store", "*.md", "*.json", "*.bat", "*.txt", ".gitignore", "app.py",
]


class RetrainingStack(Stack):
    """Retraining lambda, triggered when the drift alarm goes into ALARM."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        bucket: s3.IBucket,
        model_version_param: ssm.IStringParameter,
        drift_alarm: cloudwatch.IAlarm,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        log_group = logs.LogGroup(
            self,
            "RetrainLogs",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )

        self.retrain_function = _lambda.DockerImageFunction(
            self,
            "RetrainFunction",
            code=_lambda.DockerImageCode.from_image_asset(
                ".",
                file="lambda/retrain/Dockerfile",
                platform=ecr_assets.Platform.LINUX_ARM64,
                exclude=DOCKER_EXCLUDE,
            ),
            architecture=_lambda.Architecture.ARM_64,
            memory_size=3008,                    # more memory = more vCPUs for XGBoost
            timeout=Duration.minutes(10),
            retry_attempts=0,                    # a failed retrain shouldn't silently run twice more
            log_group=log_group,
            environment={
                "MODEL_BUCKET": bucket.bucket_name,
                "MODEL_VERSION_PARAM": model_version_param.parameter_name,
                "MIN_LABELED_ROWS": "500",
            },
        )

        bucket.grant_read_write(self.retrain_function)       # read data/labels, write models/vN/
        model_version_param.grant_read(self.retrain_function)
        model_version_param.grant_write(self.retrain_function)  # promote: flip the pointer

        # CloudWatch emits an "Alarm State Change" event to EventBridge on every transition.
        # Matching it here (instead of an alarm action on the alarm itself) keeps the
        # dependency one-way: RetrainingStack -> MonitoringStack, no circular reference.
        events.Rule(
            self,
            "OnDriftAlarm",
            description="Retrain when the drift alarm enters ALARM",
            event_pattern=events.EventPattern(
                source=["aws.cloudwatch"],
                detail_type=["CloudWatch Alarm State Change"],
                resources=[drift_alarm.alarm_arn],
                detail={"state": {"value": ["ALARM"]}},
            ),
            targets=[targets.LambdaFunction(self.retrain_function, retry_attempts=0)],
        )

        CfnOutput(self, "RetrainFunctionName", value=self.retrain_function.function_name)
