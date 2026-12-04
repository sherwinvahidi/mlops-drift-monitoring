from aws_cdk import RemovalPolicy, Stack
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_deployment as s3deploy
from aws_cdk import aws_ssm as ssm
from constructs import Construct


class StorageStack(Stack):
    """Model bucket (versioned model artifacts), the "current model" pointer, predictions table."""

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Layout:  models/v1/model.json, models/v1/baseline_stats.json, models/v1/metrics.json
        #          models/v2/...  (written later by the retraining lambda)
        self.bucket = s3.Bucket(
            self,
            "ModelBucket",
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        # Upload the locally trained v1 artifacts on deploy.
        # Path is relative to the project root (where you run `cdk`).
        # prune=False: never delete other files under models/ (e.g. v2 from retraining).
        s3deploy.BucketDeployment(
            self,
            "DeployModelV1",
            sources=[s3deploy.Source.asset(
                "training/artifacts", exclude=["best_params.json", "*.csv"]   # csv = local caches
            )],
            destination_bucket=self.bucket,
            destination_key_prefix="models/v1/",
            prune=False,
        )

        # The original training split, for the retraining lambda (original + new labels).
        s3deploy.BucketDeployment(
            self,
            "DeployTrainingData",
            sources=[s3deploy.Source.asset("training/data")],
            destination_bucket=self.bucket,
            destination_key_prefix="data/",
            prune=False,
        )

        # Which version the inference lambda should serve. Retraining flips this to "v2".
        # No parameter_name -> CDK generates one; consumers get it via .parameter_name.
        self.model_version_param = ssm.StringParameter(
            self,
            "CurrentModelVersion",
            string_value="v1",
            description="Model version the inference lambda serves (models/<version>/)",
        )

        # One item per prediction. Only access pattern: "all predictions in a time window"
        # (drift lambda), so the keys are built around time:
        #   PK time_bucket = "2026-12-03T22"                       (UTC hour)
        #   SK ts_id       = "2026-12-03T22:41:07.123Z#<uuid>"     (sorts by time; uuid = unique)
        # Query: time_bucket = <hour> AND ts_id >= <window start>. Never Scan.
        self.predictions_table = dynamodb.Table(
            self,
            "PredictionsTable",
            partition_key=dynamodb.Attribute(name="time_bucket", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="ts_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            time_to_live_attribute="expires_at",   # DynamoDB deletes expired items for free
            removal_policy=RemovalPolicy.DESTROY,
        )
