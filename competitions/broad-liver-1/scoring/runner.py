"""Runner of broad-liver-1 (Part 1: predict the lipid and mitochondria channels of every cell).

- `load_data()` is what `crunch_tools.load_data()` returns: the training cells and the cells to infer.
- `run()` trains (if asked), then infers into `prediction_images.tar`, then checks the archive.
- `execute()` gives the user's `train()` and `infer()` their arguments.

Local test: the notebook sets `LOCAL_TEST_PERCENT` (a share from 0 to 1). That share of the training
cells of each well is kept aside: `train()` does not see it, and `infer()` predicts it, so the
notebook can score the predictions against the real channels. Missing or invalid means 0: `infer()`
then predicts the cells to infer, as in the cloud.
"""

import gzip
import io
import os
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar

import numpy
import numpy.typing as npt
import pandas
import tifffile
from crunch.utils import smart_call

if TYPE_CHECKING:
    from crunch.runner.unstructured import RunnerContext, RunnerExecutorContext, UserModule
    from torch.utils.data import Dataset as _DatasetBase
else:
    _DatasetBase = Generic  # torch is not needed at run time: a DataLoader only calls __len__ and __getitem__


PREDICTION_FILE_NAME = "prediction_images.tar"
TRAIN_DIRECTORY_NAME = "train"
INFER_DIRECTORY_NAME = "infer"
DINO_DIRECTORY_NAME = "dinov2-small"
LOCAL_TEST_PERCENT_NAME = "LOCAL_TEST_PERCENT"

CONDITION_CODES = {"baseline": 0, "FFA": 1}
CROP_SHAPE = (2, 128, 128)
SUFFIX = ".tif.gz"
SPOOL_INFIX = ".spool-"


class Cell(NamedTuple):
    cell_id: str
    condition: int  # 0 = baseline, 1 = FFA
    inputs: npt.NDArray[numpy.float32]  # [2, 128, 128] Hoechst, Phalloidin/WGA, counts / 65535
    cell_mask: npt.NDArray[numpy.bool_]  # [128, 128]
    nucleus_mask: npt.NDArray[numpy.bool_]  # [128, 128]


class TrainingCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: npt.NDArray[numpy.float32]
    cell_mask: npt.NDArray[numpy.bool_]
    nucleus_mask: npt.NDArray[numpy.bool_]
    target: npt.NDArray[numpy.float32]  # [2, 128, 128] BODIPY/SYTO14, MitoTracker, counts / 65535, 0 where not released
    visible: npt.NDArray[numpy.bool_]  # [128, 128] pixels where `target` is released


CellType = TypeVar("CellType", Cell, TrainingCell)


class CellDataset(_DatasetBase[CellType]):
    """The cells of one directory (`train/` or `infer/`), optionally a subset of its rows.

    The arrays are memory-mapped: a cell is read from disk only when it is asked for. Sending the
    dataset to another process (a DataLoader worker) sends only the directory and the rows.
    """

    def __init__(
        self,
        directory: "str | Path",
        cell_type: "type[CellType]",
        rows: "npt.NDArray[numpy.intp] | None" = None,
        metadata: "pandas.DataFrame | None" = None,
    ) -> None:
        """`rows`: a subset of the rows of `cells.csv`; `metadata`: those rows, when already read (then `rows` is required)."""
        self.directory = Path(directory)
        self.cell_type: "type[CellType]" = cell_type
        self.complete = rows is None  # every cell of the directory, in file order

        if metadata is not None:
            if rows is None or len(rows) != len(metadata):
                raise ValueError("`metadata` must come with `rows`, one row each")
            table = metadata
        else:
            table = pandas.read_csv(self.directory / "cells.csv")
            if rows is not None:
                table = table.iloc[rows]

        self.rows: npt.NDArray[numpy.intp] = numpy.arange(len(table)) if rows is None else numpy.asarray(rows, dtype=numpy.intp)
        self.metadata: pandas.DataFrame = table.reset_index(drop=True)

        self._cell_ids: list[str] = [str(cell_id) for cell_id in self.metadata["cell_id"]]
        self._positions: dict[str, int] = {cell_id: position for position, cell_id in enumerate(self._cell_ids)}
        self._conditions: list[int] = [CONDITION_CODES[str(condition)] for condition in self.metadata["condition"]]
        self._arrays: "dict[str, npt.NDArray[Any]] | None" = None
        self._embeddings: "_Embeddings | None" = None

    @property
    def training(self) -> bool:
        return self.cell_type is TrainingCell

    @property
    def cell_ids(self) -> list[str]:
        return list(self._cell_ids)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_arrays"] = None
        state["_embeddings"] = None
        return state

    @property
    def arrays(self) -> "dict[str, npt.NDArray[Any]]":
        if self._arrays is None:
            names = ["inputs", "cell", "nucleus"] + (["target", "visible"] if self.training else [])
            self._arrays = {name: numpy.load(self.directory / f"{name}.npy", mmap_mode="r") for name in names}

        return self._arrays

    @property
    def embeddings(self) -> "_Embeddings":
        """Channel name -> float32 [N, 384], in dataset order (training cells: 4 channels, cells to infer: the 2 inputs).

        A channel is opened when it is asked for. For a complete dataset it stays memory-mapped (read-only, nothing is
        loaded in memory); a subset copies its rows of that channel only.
        """
        if self._embeddings is None:
            self._embeddings = _Embeddings(self.directory / "embeddings", None if self.complete else self.rows)

        return self._embeddings

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[CellType]:
        for position in range(len(self)):
            yield self[position]

    def __getitem__(self, key: "int | str") -> CellType:
        if isinstance(key, str):
            if key not in self._positions:
                raise KeyError(f"no cell {key!r} in this dataset")

            position = self._positions[key]
        else:
            position = range(len(self))[key]  # also checks the bounds and handles negative positions

        row, arrays = int(self.rows[position]), self.arrays
        fields: dict[str, Any] = {
            "cell_id": self._cell_ids[position],
            "condition": self._conditions[position],
            "inputs": arrays["inputs"][row].astype(numpy.float32) / 65535,
            "cell_mask": numpy.array(arrays["cell"][row], dtype=numpy.bool_),
            "nucleus_mask": numpy.array(arrays["nucleus"][row], dtype=numpy.bool_),
        }

        if self.training:
            fields["target"] = arrays["target"][row].astype(numpy.float32) / 65535
            fields["visible"] = numpy.array(arrays["visible"][row], dtype=numpy.bool_)

        return self.cell_type(**fields)

    def __repr__(self) -> str:
        return f"CellDataset[{self.cell_type.__name__}](cells={len(self)}, directory={str(self.directory)!r})"


class _Embeddings(Mapping[str, "npt.NDArray[numpy.float32]"]):
    """Channel name -> embeddings, opened on first access."""

    def __init__(self, directory: Path, rows: "npt.NDArray[numpy.intp] | None") -> None:
        self._paths = {path.stem: path for path in sorted(directory.glob("*.npy"))}
        self._rows = rows
        self._opened: "dict[str, npt.NDArray[numpy.float32]]" = {}

    def __getitem__(self, name: str) -> "npt.NDArray[numpy.float32]":
        if name not in self._opened:
            array: "npt.NDArray[numpy.float32]" = numpy.load(self._paths[name], mmap_mode="r")
            self._opened[name] = array if self._rows is None else numpy.asarray(array[self._rows])

        return self._opened[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __repr__(self) -> str:
        return f"Embeddings({list(self._paths)})"


class PredictionWriter:
    """Writes `prediction_images.tar`, one crop at a time, from any process.

    `write()` stores each crop as an uncompressed TIFF in a spool directory next to the archive, with a
    unique random name (`prediction_images.tar.spool-1a2b3c4d`), so a spool left by an interrupted run is never
    reused. The file is created exclusively ("xb"): writing a cell twice fails, even from two processes.
    `close()` (runner side) checks that every cell is there, then packs the files in sorted order,
    gzip-compressed by a few threads, deleting each file once it is in the archive.
    """

    def __init__(self, path: "str | Path", cell_ids: Iterable[str], threads: int = 4) -> None:
        self.path = Path(path)
        self.expected: frozenset[str] = frozenset(cell_ids)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spool = Path(tempfile.mkdtemp(prefix=self.path.name + SPOOL_INFIX, dir=self.path.parent))
        self.threads = threads
        self._pid = os.getpid()

    def write(self, cell_id: str, crop: Any) -> None:
        """`crop`: [2, 128, 128], floats in counts / 65535 (like `target`) or uint16 counts; a torch tensor is accepted too."""
        if cell_id not in self.expected:
            raise KeyError(f"cell {cell_id!r} is not one of the cells to infer")

        counts = _as_counts(crop)  # before opening the file: an invalid crop must not leave an empty file behind

        try:
            with open(self.spool / f"{cell_id}.tif", "xb") as file:
                tifffile.imwrite(file, counts)  # uncompressed TIFF
        except FileExistsError:
            raise ValueError(f"cell {cell_id!r} was already written") from None

    def close(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("close() must be called by the process that created the writer")

        names = sorted(os.listdir(self.spool))
        written = {name.removesuffix(".tif") for name in names}
        if unknown := written - self.expected:
            raise ValueError(f"unexpected files in the spool, for example {sorted(unknown)[:3]}")
        if missing := self.expected - written:
            raise ValueError(f"{len(missing)} cells were not written, for example {sorted(missing)[:3]}")

        paths = [self.spool / name for name in names]
        with tarfile.open(self.path, "w") as tar, ThreadPoolExecutor(self.threads) as pool:
            batch_size = 256

            for start in range(0, len(paths), batch_size):  # n at a time, to bound the memory
                batch = paths[start:start + batch_size]

                for path, data in zip(batch, pool.map(_compress_file, batch)):
                    info = tarfile.TarInfo(path.stem + SUFFIX)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                    path.unlink()

        self.spool.rmdir()


def _compress_file(path: Path) -> bytes:
    return gzip.compress(path.read_bytes(), compresslevel=6, mtime=0)


def _as_counts(crop: Any) -> npt.NDArray[numpy.uint16]:
    if hasattr(crop, "detach"):  # a torch tensor, possibly on the GPU
        crop = crop.detach()

        if crop.is_floating_point():
            crop = crop.float()  # numpy has no bfloat16

        crop = crop.cpu().numpy()

    array = numpy.asarray(crop)

    if array.shape != CROP_SHAPE:
        raise ValueError(f"crop of shape {array.shape}, expected {CROP_SHAPE}")
    if array.dtype == numpy.uint16:
        return array
    if numpy.issubdtype(array.dtype, numpy.floating):
        if not numpy.isfinite(array).all():
            raise ValueError("crop contains NaN or infinite values")
        return numpy.round(numpy.clip(array, 0, 1) * 65535).astype(numpy.uint16)

    raise TypeError(f"crop of type {array.dtype}: expected floats (counts / 65535) or uint16 counts")


def load_data(
    data_directory_path: str,
) -> "tuple[CellDataset[TrainingCell], CellDataset[Cell]]":
    return (
        _load_train_dataset(data_directory_path),
        _load_infer_dataset(data_directory_path),
    )


def run(
    context: "RunnerContext",
    data_directory_path: str,
    prediction_directory_path: str,
):
    if context.force_first_train:
        context.execute(
            command="train",
        )

    context.execute(
        command="infer",
    )

    _check_prediction_directory(
        context=context,
        prediction_directory_path=prediction_directory_path,
    )


def execute(
    context: "RunnerExecutorContext",
    module: "UserModule",
    data_directory_path: str,
    model_directory_path: str,
    prediction_directory_path: str,
):
    default_values = {
        "model_directory_path": model_directory_path,
        "dino_directory_path": os.path.join(data_directory_path, DINO_DIRECTORY_NAME),
    }

    local_test_percent = _get_local_test_percent(module) if context.is_local else 0.0

    def train():
        train_function = module.get_function("train")

        if local_test_percent > 0:
            train_dataset, held_out_dataset = _split_local_test(_load_train_dataset(data_directory_path), local_test_percent)
            print(f"local test: {len(held_out_dataset)} training cells ({local_test_percent:.0%} of each well) are kept aside")
        else:
            train_dataset = _load_train_dataset(data_directory_path)

        smart_call(
            train_function,
            default_values,
            {
                "dataset": train_dataset,
            },
        )

    def infer():
        infer_function = module.get_function("infer")

        if local_test_percent > 0:
            _, infer_dataset = _split_local_test(_load_train_dataset(data_directory_path), local_test_percent)
            print(f"local test: {len(infer_dataset)} training cells ({local_test_percent:.0%} of each well) are predicted")
        else:
            infer_dataset = _load_infer_dataset(data_directory_path)

        prediction_writer = PredictionWriter(
            os.path.join(prediction_directory_path, PREDICTION_FILE_NAME),
            infer_dataset.cell_ids,
        )

        smart_call(
            infer_function,
            default_values,
            {
                "dataset": infer_dataset,
                "prediction_writer": prediction_writer,
            },
        )

        prediction_writer.close()

    return {
        "train": train,
        "infer": infer,
    }


def _load_train_dataset(data_directory_path: str) -> CellDataset[TrainingCell]:
    return CellDataset(os.path.join(data_directory_path, TRAIN_DIRECTORY_NAME), TrainingCell)


def _load_infer_dataset(data_directory_path: str) -> CellDataset[Cell]:
    return CellDataset(os.path.join(data_directory_path, INFER_DIRECTORY_NAME), Cell)


def _get_local_test_percent(module: "UserModule") -> float:
    value = module.get_value(LOCAL_TEST_PERCENT_NAME, default=None)

    if value is None:
        print(f"local test: `{LOCAL_TEST_PERCENT_NAME}` is not set, using 0: `infer()` will predict the cells to infer")
        return 0.0

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        print(f"local test: `{LOCAL_TEST_PERCENT_NAME}` must be a number from 0 to 1, got {value!r}: using 0")
        return 0.0

    return float(value)


def _split_local_test(
    dataset: CellDataset[TrainingCell],
    percent: float,
) -> "tuple[CellDataset[TrainingCell], CellDataset[Cell]]":
    """Keeps aside the first `percent` of the training cells of each well (cells are sorted by well, then position)."""
    keep: list[int] = []
    held: list[int] = []

    for _, positions in dataset.metadata.groupby("well", sort=True).indices.items():
        count = int(round(len(positions) * percent))
        held.extend(positions[:count])
        keep.extend(positions[count:])

    keep, held = sorted(keep), sorted(held)
    return (
        CellDataset(dataset.directory, TrainingCell, dataset.rows[keep], dataset.metadata.iloc[keep]),
        CellDataset(dataset.directory, Cell, dataset.rows[held], dataset.metadata.iloc[held]),
    )


def _check_prediction_directory(
    *,
    context: "RunnerContext",
    prediction_directory_path: str,
) -> None:
    file_names = set(os.listdir(prediction_directory_path))

    missing = PREDICTION_FILE_NAME not in file_names
    if missing:
        context.log(f"missing expected file in prediction directory: {PREDICTION_FILE_NAME}", error=True)

    file_names = sorted(file_names - {PREDICTION_FILE_NAME})
    for file_name in file_names:
        if file_name.startswith(PREDICTION_FILE_NAME + SPOOL_INFIX):
            # not cleaned locally (the cloud starts from an empty directory): left by an interrupted run, never reused
            context.log(f"leftover spool of an interrupted run, it can be deleted: {file_name}")
        else:
            context.log(f"unexpected file in prediction directory: {file_name}", error=True)

    if (missing or file_names) and not context.is_local:
        sys.exit(1)
