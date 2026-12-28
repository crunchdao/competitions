import inspect
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy
import numpy.typing
import pandas
from crunch.utils import smart_call

if TYPE_CHECKING:
    from crunch.runner.unstructured import RunnerContext, RunnerExecutorContext, UserModule

LOCAL_TEST_PERCENT_NAME = "LOCAL_TEST_PERCENT"
DEFAULT_LOCAL_TEST_PERCENT = 0.1


class LocalSplit(NamedTuple):
    x_train: pandas.DataFrame
    y_train: "pandas.Series[bool]"
    x_test: pandas.DataFrame


def load_data(
    data_directory_path: str,
) -> "tuple[pandas.DataFrame, pandas.Series[bool]]":
    x_train = pandas.read_parquet(os.path.join(data_directory_path, "X_train.parquet"))
    y_train = pandas.read_parquet(os.path.join(data_directory_path, "y_train.parquet"))["structural_breakpoint"]

    return x_train, y_train


def run(
    context: "RunnerContext",
    prediction_directory_path: str,
) -> None:
    if context.force_first_train:
        context.execute(
            command="train",
        )

    prediction_parquet_file_path = os.path.join(prediction_directory_path, "prediction.parquet")

    context.execute(
        command="infer",
        parameters={
            "prediction_parquet_file_path": prediction_parquet_file_path,
        }
    )

    prediction = pandas.read_parquet(prediction_parquet_file_path)

    if context.is_determinism_check_enabled:
        tolerance = 1e-8

        context.logger.info(f"checking determinism by executing the inference again (tolerance: {tolerance})")

        prediction_determinism_parquet_file_path = os.path.join(prediction_directory_path, "prediction.determinism.parquet")

        context.execute(
            command="infer",
            parameters={
                "prediction_parquet_file_path": prediction_determinism_parquet_file_path,
            }
        )

        prediction2 = pandas.read_parquet(prediction_determinism_parquet_file_path)
        os.unlink(prediction_determinism_parquet_file_path)

        is_deterministic = numpy.allclose(prediction.loc[prediction2.index], prediction2, atol=tolerance)
        context.report_determinism(is_deterministic)


def execute(
    context: "RunnerExecutorContext",
    module: "UserModule",
    data_directory_path: str,
    model_directory_path: str,
) -> dict[str, Callable[..., None]]:
    default_values: dict[str, Any] = {
        "data_directory_path": data_directory_path,
        "model_directory_path": model_directory_path,
    }

    local_test_percent = _get_local_test_percent(module) if context.is_local else 0.0

    def train() -> None:
        x_train, y_train = load_data(data_directory_path)

        if context.is_local:
            total = len(y_train)
            x_train, y_train, _ = _split_local_test(x_train, y_train, local_test_percent)
            _log_local_test(f"training on {len(y_train)} series, {total - len(y_train)} ({local_test_percent:.0%}) are kept aside")

        context.trip_data_fuse()

        train_function = module.get_function("train")

        smart_call(
            train_function,
            default_values,
            {
                "x_train": x_train,
                "X_train": x_train,
                "y_train": y_train,
            }
        )

    def infer(
        prediction_parquet_file_path: str,
    ) -> None:
        if context.is_local:
            x_train, y_train = load_data(data_directory_path)
            split = _split_local_test(x_train, y_train, local_test_percent)
            x_test = split.x_test
            _log_local_test(f"predicting the {len(y_train) - len(split.y_train)} series kept aside")

            del x_train, y_train, split
        else:
            x_test = pandas.read_parquet(os.path.join(data_directory_path, "X_test.parquet"))

        context.trip_data_fuse()

        infer_function = module.get_function("infer")

        if inspect.isgeneratorfunction(infer_function):
            raise ValueError("`infer()` must not use `yield`: it receives all the series at once in `X_test`, and must return one prediction per series")

        result = smart_call(
            infer_function,
            default_values,
            {
                "X_test": x_test,
                "x_test": x_test,
            }
        )

        prediction = _post_process_infer_prediction_result(
            result,
            x_test,
        )

        prediction.to_parquet(prediction_parquet_file_path)

    return {
        "train": train,
        "infer": infer,
    }


def _log_local_test(message: str) -> None:
    print(f"local test: {message}", file=sys.stderr)


def _get_local_test_percent(module: "UserModule") -> float:
    value: object = module.get_value(LOCAL_TEST_PERCENT_NAME, default=None)

    if value is None:
        _log_local_test(f"`{LOCAL_TEST_PERCENT_NAME}` is not set, using {DEFAULT_LOCAL_TEST_PERCENT:g}")
        return DEFAULT_LOCAL_TEST_PERCENT

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        hint = ""
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 <= value < 100:
            hint = f" For {value:g}%, write `{LOCAL_TEST_PERCENT_NAME} = {value / 100:g}`."

        raise ValueError(f"`{LOCAL_TEST_PERCENT_NAME}` is a share of the training series, between 0 and 1 (both excluded), but it is {value!r}.{hint}")

    return float(value)


def _split_local_test(
    x_train: pandas.DataFrame,
    y_train: "pandas.Series[bool]",
    percent: float,
) -> LocalSplit:
    """Keep aside the last `percent` of the training series, at least one, and leave at least one to train on."""

    ids = numpy.sort(y_train.index.unique().to_numpy())
    count = min(max(int(round(len(ids) * percent)), 1), len(ids) - 1)
    held_out_ids = ids[len(ids) - count:]

    x_held_out = x_train.index.get_level_values("id").isin(held_out_ids)
    y_held_out = y_train.index.isin(held_out_ids)

    return LocalSplit(
        x_train=_select(x_train, ~x_held_out),
        y_train=y_train[~y_held_out],
        x_test=_select(x_train, x_held_out),
    )


def _select(x: pandas.DataFrame, mask: "numpy.typing.NDArray[numpy.bool_]") -> pandas.DataFrame:
    selected = x[mask]
    assert isinstance(selected.index, pandas.MultiIndex)

    # otherwise, the index still lists the other series
    return selected.set_axis(selected.index.remove_unused_levels(), axis="index")


def _post_process_infer_prediction_result(
    result: Any,
    X_test: pandas.DataFrame,
) -> pandas.DataFrame:
    if isinstance(result, pandas.Series):
        result = pandas.DataFrame(
            data={
                "prediction": result.values,
            },
            index=result.index,
        )

    elif isinstance(result, (numpy.ndarray, list)):
        result = pandas.DataFrame(
            data={
                "prediction": cast(Any, result),
            },
            index=pandas.Index(
                data=sorted(X_test.index.get_level_values(0).unique()),
                name="id",
            ),
        )

    if not isinstance(result, pandas.DataFrame):
        raise ValueError(f"`infer()` must return a pandas.Series, a pandas.DataFrame, a numpy.ndarray or a list, got: {type(result).__name__}")

    return result
