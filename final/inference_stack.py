from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_apigateway as apigw
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_lambda as _lambda
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from final.config import Timing

METRIC_NAMESPACE = "MlopsDrift"


class InferenceStack(Stack):
    """Inference lambda (Docker image) behind a REST API: POST /predict, plus its metrics."""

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

        log_group = logs.LogGroup(
            self,
            "InferenceLogs",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # Apple Silicon builds ARM images, so run the function on ARM64 too.
        # Both lines must agree, or Lambda fails with "exec format error".
        self.function = _lambda.DockerImageFunction(
            self,
            "InferenceFunction",
            code=_lambda.DockerImageCode.from_image_asset(
                "lambda/inference",
                platform=ecr_assets.Platform.LINUX_ARM64,
            ),
            architecture=_lambda.Architecture.ARM_64,
            memory_size=1024,
            timeout=Duration.seconds(30),
            log_group=log_group,
            environment={
                "MODEL_BUCKET": bucket.bucket_name,
                "MODEL_VERSION_PARAM": model_version_param.parameter_name,
                "MODEL_CACHE_TTL_SECONDS": str(timing.model_cache_ttl_seconds),
                "PREDICTIONS_TABLE": predictions_table.table_name,
                "PREDICTION_TTL_DAYS": "7",
            },
        )

        bucket.grant_read(self.function)
        model_version_param.grant_read(self.function)
        predictions_table.grant_write_data(self.function)

        api = apigw.RestApi(
            self,
            "PredictionApi",
            deploy_options=apigw.StageOptions(stage_name="prod"),
        )
        api.root.add_resource("predict").add_method(
            "POST", apigw.LambdaIntegration(self.function)
        )

        # ---- Metrics from log lines (no extra API calls in the request path) ----------
        # Each prediction prints {"event": "prediction", "latency_ms": ..., "prediction": 0|1}.
        is_prediction = logs.FilterPattern.string_value("$.event", "=", "prediction")

        latency_filter = logs.MetricFilter(
            self,
            "LatencyFilter",
            log_group=log_group,
            filter_pattern=is_prediction,
            metric_namespace=METRIC_NAMESPACE,
            metric_name="LatencyMs",
            metric_value="$.latency_ms",
            unit=cloudwatch.Unit.MILLISECONDS,
        )

        # Value = the 0/1 prediction, so one metric gives three statistics:
        #   SampleCount = number of predictions, Sum = positives, Average = positive rate.
        prediction_filter = logs.MetricFilter(
            self,
            "PredictionFilter",
            log_group=log_group,
            filter_pattern=is_prediction,
            metric_namespace=METRIC_NAMESPACE,
            metric_name="Prediction",
            metric_value="$.prediction",
        )

        # Counts DynamoDB write failures (the request still succeeds).
        logging_errors_filter = logs.MetricFilter(
            self,
            "LoggingErrorsFilter",
            log_group=log_group,
            filter_pattern=logs.FilterPattern.string_value("$.event", "=", "prediction_log_failed"),
            metric_namespace=METRIC_NAMESPACE,
            metric_name="PredictionLogErrors",
            metric_value="1",
            default_value=0,   # report 0 (not "no data") in periods with logs but no errors
        )

        # Which model version answered (v1 -> 1, v2 -> 2): shows retraining as a step.
        model_version_filter = logs.MetricFilter(
            self,
            "ModelVersionFilter",
            log_group=log_group,
            filter_pattern=is_prediction,
            metric_namespace=METRIC_NAMESPACE,
            metric_name="ModelVersion",
            metric_value="$.model_version_num",
        )

        # Exposed for the dashboard (DashboardStack).
        period = Duration.minutes(1)
        self.latency_p95 = latency_filter.metric(statistic="p95", period=period)
        self.prediction_count = prediction_filter.metric(statistic="SampleCount", period=period)
        self.positive_rate = prediction_filter.metric(statistic="Average", period=period)
        self.logging_errors = logging_errors_filter.metric(statistic="Sum", period=period)
        self.model_version = model_version_filter.metric(statistic="Maximum", period=period)

        self.api_url = api.url
        CfnOutput(self, "PredictUrl", value=f"{api.url}predict")
