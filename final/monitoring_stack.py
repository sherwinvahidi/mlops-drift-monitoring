from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from final.config import Timing
from final.inference_stack import METRIC_NAMESPACE

DRIFT_THRESHOLD = 0.25   # PSI > 0.25 = major shift (rule of thumb)


class MonitoringStack(Stack):
    """Scheduled drift lambda -> DriftScore metric -> alarm (retraining hooks in at step 6)."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        bucket: s3.IBucket,
        model_version_param: ssm.IStringParameter,
        predictions_table: dynamodb.ITable,
        timing: Timing,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        check_every = Duration.minutes(timing.check_every_minutes)

        log_group = logs.LogGroup(
            self,
            "DriftLogs",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # Plain zip lambda, not Docker: PSI needs only the standard library + boto3,
        # which the Python runtime already includes.
        self.drift_function = _lambda.Function(
            self,
            "DriftFunction",
            runtime=_lambda.Runtime.PYTHON_3_13,
            architecture=_lambda.Architecture.ARM_64,
            handler="lambda_function.lambda_handler",
            code=_lambda.Code.from_asset("lambda/drift"),
            memory_size=512,
            timeout=Duration.seconds(60),
            log_group=log_group,
            environment={
                "PREDICTIONS_TABLE": predictions_table.table_name,
                "MODEL_BUCKET": bucket.bucket_name,
                "MODEL_VERSION_PARAM": model_version_param.parameter_name,
                "METRIC_NAMESPACE": METRIC_NAMESPACE,
                "WINDOW_MINUTES": str(timing.window_minutes),
                "MIN_SAMPLES": "200",
            },
        )

        predictions_table.grant_read_data(self.drift_function)
        bucket.grant_read(self.drift_function)
        model_version_param.grant_read(self.drift_function)
        cloudwatch.Metric.grant_put_metric_data(self.drift_function)

        events.Rule(
            self,
            "DriftSchedule",
            schedule=events.Schedule.rate(check_every),
            targets=[targets.LambdaFunction(self.drift_function)],
        )

        # ---- Metrics + alarm ---------------------------------------------------------
        def drift_metric(name: str, statistic: str = "Maximum") -> cloudwatch.Metric:
            return cloudwatch.Metric(
                namespace=METRIC_NAMESPACE, metric_name=name, statistic=statistic, period=check_every
            )

        self.drift_score = drift_metric("DriftScore")
        self.prediction_psi = drift_metric("PredictionPSI")
        self.drifted_feature_count = drift_metric("DriftedFeatureCount")
        self.sample_size = drift_metric("DriftSampleSize")

        # One check above the threshold is enough: the lambda reports 0 for windows with
        # < MIN_SAMPLES predictions, which is what keeps noise out.
        # Missing data (e.g. the lambda failed) = not breaching.
        self.drift_alarm = cloudwatch.Alarm(
            self,
            "DriftAlarm",
            alarm_description=f"Max feature PSI > {DRIFT_THRESHOLD} over the last drift window",
            metric=self.drift_score,
            threshold=DRIFT_THRESHOLD,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            evaluation_periods=1,
            datapoints_to_alarm=1,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )

        CfnOutput(self, "DriftFunctionName", value=self.drift_function.function_name)
        CfnOutput(self, "DriftAlarmName", value=self.drift_alarm.alarm_name)
