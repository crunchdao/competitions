import os

import numpy
import pandas
import pandas.api.types
import sklearn.metrics
from crunch.api import Metric, Target
from crunch.unstructured import ScoredMetric
from crunch.unstructured.utils import delta_message
from crunch.utils import Tracer


class ParticipantVisibleError(Exception):
    """Custom exception for errors related to participant visibility."""


tracer = Tracer()


def check(
    prediction_directory_path: str,
    data_directory_path: str,
) -> None:
    prediction = _load_prediction(prediction_directory_path)

    with tracer.log("Check for required columns"):
        difference = delta_message(
            {'prediction'},
            set(prediction.columns),
        )

        if difference:
            raise ParticipantVisibleError(f"Columns do not match: {difference}")

    with tracer.log("Check for dtypes"):
        if not pandas.api.types.is_float_dtype(prediction["prediction"].dtype):
            raise ParticipantVisibleError("Column 'prediction' must be of type float")

        if not pandas.api.types.is_integer_dtype(prediction.index.dtype):
            raise ParticipantVisibleError("Index must be of type int")

    with tracer.log("Check for nan and inf"):
        if prediction["prediction"].isna().any():
            raise ParticipantVisibleError("Prediction must not contain NaN values")

        replaced = prediction["prediction"].replace([numpy.inf, -numpy.inf], numpy.nan)
        if replaced.isna().any():
            raise ParticipantVisibleError("Prediction must not contain infinite values")

    y_test = _load_y_test(data_directory_path)
    with tracer.log("Check for ids"):
        difference = delta_message(
            y_test.index,
            prediction.index,
        )

        if difference:
            raise ParticipantVisibleError(f"IDs do not match: {difference}")

        if len(prediction.index) != len(y_test.index):
            raise ParticipantVisibleError("Duplicate IDs found.")


def score(
    prediction_directory_path: str,
    data_directory_path: str,
    target_and_metrics: list[tuple[Target, list[Metric]]],
) -> dict[int, ScoredMetric]:
    metric = target_and_metrics[0][1][0]  # [first entry], [take list of metrics], [take first metric]
    assert metric.name == "roc-auc", "missing roc-auc metric"

    prediction = _load_prediction(prediction_directory_path)
    y_test = _load_y_test(data_directory_path)

    with tracer.log("Reindex prediction"):
        prediction = prediction.reindex(y_test.index)

        if prediction["prediction"].isna().any():
            raise ParticipantVisibleError("Reindex resulted in NaN values")

    with tracer.log("Call roc_auc_score"):
        value = float(sklearn.metrics.roc_auc_score(
            y_test,
            prediction["prediction"],
        ))

    return {
        metric.id: ScoredMetric(value, [])
    }


def _load_prediction(prediction_directory_path: str) -> pandas.DataFrame:
    path = os.path.join(prediction_directory_path, "prediction.parquet")

    with tracer.log("Loading prediction"):
        return pandas.read_parquet(path)


def _load_y_test(data_directory_path: str) -> "pandas.Series[bool]":
    path = os.path.join(data_directory_path, "y_test.parquet")

    with tracer.log("Loading y_test"):
        return pandas.read_parquet(path)["structural_breakpoint"]
