from aws_cdk import CfnOutput, Duration, Stack
from aws_cdk import aws_cloudwatch as cloudwatch
from constructs import Construct

from final.config import Timing
from final.inference_stack import METRIC_NAMESPACE, InferenceStack
from final.monitoring_stack import DRIFT_THRESHOLD, MonitoringStack
from final.retraining_stack import RetrainingStack


class DashboardStack(Stack):
    """One CloudWatch dashboard for the whole loop. Created last so it can read every stack."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        inference: InferenceStack,
        monitoring: MonitoringStack,
        retraining: RetrainingStack,
        timing: Timing,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        check_every = Duration.minutes(timing.check_every_minutes)
        minute = Duration.minutes(1)

        def graph(title: str, left: list, **kw) -> cloudwatch.GraphWidget:
            return cloudwatch.GraphWidget(title=title, left=left, width=12, height=6, **kw)

        # Every feature's PSI without listing 21 metrics: a SEARCH over the Feature dimension.
        feature_psi = cloudwatch.MathExpression(
            expression=(
                f"SEARCH('{{{METRIC_NAMESPACE},Feature}} MetricName=\"FeaturePSI\"', "
                f"'Maximum', {check_every.to_seconds()})"
            ),
            using_metrics={},
            label="",
            period=check_every,
        )
        threshold = cloudwatch.HorizontalAnnotation(
            value=DRIFT_THRESHOLD, label="alarm threshold", color=cloudwatch.Color.RED
        )

        dashboard = cloudwatch.Dashboard(
            self,
            "Dashboard",
            default_interval=Duration.hours(1),
        )
        dashboard.add_widgets(
            cloudwatch.TextWidget(
                markdown=(
                    "## Model serving & drift monitoring\n"
                    f"Drift is checked every **{timing.check_every_minutes} min** over the last "
                    f"**{timing.window_minutes} min** of predictions. PSI above "
                    f"**{DRIFT_THRESHOLD}** sets off the alarm, which triggers retraining."
                ),
                width=18,
                height=3,
            ),
            cloudwatch.AlarmStatusWidget(
                title="Drift alarm", alarms=[monitoring.drift_alarm], width=6, height=3
            ),
        )
        dashboard.add_widgets(
            graph("Drift score (max feature PSI)", [monitoring.drift_score],
                  left_annotations=[threshold]),
            graph("Model version serving predictions", [inference.model_version],
                  left_y_axis=cloudwatch.YAxisProps(min=0)),
        )
        dashboard.add_widgets(
            graph("PSI per feature", [feature_psi], left_annotations=[threshold]),
            graph("Predicted-positive rate", [inference.positive_rate],
                  right=[monitoring.prediction_psi],
                  left_y_axis=cloudwatch.YAxisProps(min=0, max=1)),
        )
        dashboard.add_widgets(
            graph("Predictions per minute", [inference.prediction_count],
                  right=[monitoring.sample_size]),
            graph("Inference latency p95 (ms)", [inference.latency_p95]),
        )
        dashboard.add_widgets(
            graph("Retraining runs", [
                retraining.retrain_function.metric_invocations(statistic="Sum", period=minute),
                retraining.retrain_function.metric_errors(statistic="Sum", period=minute),
            ], right=[retraining.retrain_function.metric_duration(statistic="Maximum", period=minute)]),
            graph("Prediction logging errors", [inference.logging_errors]),
        )

        CfnOutput(
            self,
            "DashboardUrl",
            value=(
                f"https://{self.region}.console.aws.amazon.com/cloudwatch/home"
                f"?region={self.region}#dashboards:name={dashboard.dashboard_name}"
            ),
        )
