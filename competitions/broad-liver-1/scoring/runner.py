"""Runner of broad-liver-1 (Part 1: predict the lipid and mitochondria channels of every cell).

- `load_data()` is what `crunch_tools.load_data()` returns: the training cells and the cells to infer.
- `run()` trains (if asked), then infers, then checks the prediction directory.
- `execute()` gives the user's `train()` and `infer()` their arguments.

The images are whole wells, several per file (`wells/wells-00.tif`, ...): a BigTIFF with three pages per well
(image, labels, visible), cut in tiles compressed one by one. A cell's crop is cut on the fly, so only the tiles under
it are read. `cells.csv` says which file holds each cell, so more files can be added without changing anything here.

`infer()` writes, for every cell to infer, one call to `prediction_writer.write(cell_id, image, embedding, features)`.
The writer produces the three files of a prediction:
  prediction_images.tar          one `<cell_id>.tif.gz` per cell: uint16 [2, 256, 256], 0 outside the cell
  prediction_embedding.parquet   cell_id, BODIPY_0 .. BODIPY_383, MitoTracker_0 .. MitoTracker_383 (float32)
  prediction_features.parquet    cell_id, then the 23 handcrafted features (float64, NaN allowed)

Local test: the notebook sets `LOCAL_TEST_PERCENT` (a share from 0 to 1). In each well, the cells of the top band
holding that share of its training cells are kept aside: `train()` does not see them (their pixels are hidden in the
other crops too), and `infer()` predicts them, so the notebook can score the predictions against the real channels.
Without it, or with 0, `infer()` predicts the cells to infer, as in the cloud. An invalid value stops the test.
"""

import gzip
import io
import json
import mmap
import os
import shutil
import sys
import tarfile
import tempfile
import types
import warnings
from collections.abc import Iterator, Mapping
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


PREDICTION_IMAGES_FILE_NAME = "prediction_images.tar"
PREDICTION_EMBEDDING_FILE_NAME = "prediction_embedding.parquet"
PREDICTION_FEATURES_FILE_NAME = "prediction_features.parquet"
PREDICTION_FILE_NAMES = (PREDICTION_IMAGES_FILE_NAME, PREDICTION_EMBEDDING_FILE_NAME, PREDICTION_FEATURES_FILE_NAME)

TRAIN_DIRECTORY_NAME = "train"
INFER_DIRECTORY_NAME = "infer"
WELLS_DIRECTORY_NAME = "wells"
DINO_DIRECTORY_NAME = "dinov2-small"
FEATURE_MODELS_DIRECTORY_NAME = "feature-models"
LOCAL_TEST_PERCENT_NAME = "LOCAL_TEST_PERCENT"

CONDITIONS = (
    "normoxia baseline", "normoxia OA50+PA25", "normoxia OA100+PA50",
    "hypoxia baseline", "hypoxia OA50+PA25", "hypoxia OA100+PA50",
)
INPUTS = ("Hoechst", "Phalloidin_WGA", "Brightfield")
TARGETS = ("BODIPY", "MitoTracker")
CROP_SIZE = 256
CROP_SHAPE = (len(TARGETS), CROP_SIZE, CROP_SIZE)
EMBEDDING_SIZE = 384
FEATURE_NAMES = (
    # lipids, measured on BODIPY
    "Unmix_BODIPY_Cyto_Mean", "Unmix_LD_AreaFractionCyto", "Thr_BODIPY_BrightAreaFrac_Cyto", "Thr_LD_MeanArea_um2",
    "LD_Area_um2_p90", "Unmix_LD_LargeAreaFraction", "LD_CountPer100um2Cyto", "Thr_LD_Count", "NucLipid_AreaFrac",
    # mitochondria, measured on MitoTracker
    "Cytoplasm_MitoTracker_Intensity_MeanIntensity", "Mito_CV_cyto", "Cytoplasm_MitoTracker_Granularity_1",
    "Cytoplasm_MitoTracker_Granularity_2", "Cytoplasm_MitoTracker_Granularity_3", "Cytoplasm_MitoTracker_Granularity_4",
    "Cell_MitoTracker_Intensity_MassDisplacement", "v2_Mito_AreaFractionCyto", "v2_Mito_FragmentCountPer100um2Cyto",
    "v2_Mito_FragmentArea_um2_mean", "v2_Mito_LargestFragmentShare", "v2_Mito_SkeletonLengthPerFragment_um",
    "v2_Mito_BranchPerFragment", "v2_Mito_Elongation_mean",
)
EMBEDDING_COLUMNS = tuple(f"{target}_{index}" for target in TARGETS for index in range(EMBEDDING_SIZE))

SUFFIX = ".tif.gz"
SPOOL_INFIX = ".spool-"


class Cell(NamedTuple):
    cell_id: str
    condition: int  # 0 to 5, see CONDITIONS
    inputs: npt.NDArray[numpy.float32]  # [3, 256, 256] Hoechst, Phalloidin/WGA, brightfield, counts / 65535
    cell_mask: npt.NDArray[numpy.bool_]  # [256, 256]
    nucleus_mask: npt.NDArray[numpy.bool_]  # [256, 256]


class TrainingCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: npt.NDArray[numpy.float32]
    cell_mask: npt.NDArray[numpy.bool_]
    nucleus_mask: npt.NDArray[numpy.bool_]
    target: npt.NDArray[numpy.float32]  # [2, 256, 256] BODIPY, MitoTracker, counts / 65535, 0 where not released
    visible: npt.NDArray[numpy.bool_]  # [256, 256] pixels where `target` is released


CellType = TypeVar("CellType", Cell, TrainingCell)


class _WellsFile:
    """The pages of one wells file, read through a memory map (works on Windows, and threads can share it)."""

    def __init__(self, path: Path) -> None:
        self.tiff = tifffile.TiffFile(path)
        self.pages = {}
        for page in self.tiff.pages:
            key = json.loads(page.description)
            self.pages[key["plate"], key["well"], key["kind"]] = page

        with open(path, "rb") as file:
            self.bytes = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def window(self, plate: str, well: str, kind: str, top: int, left: int) -> npt.NDArray[Any]:
        """[256, 256, samples], 0 past the edge of the well; only the tiles under the window are decoded."""
        page = self.pages[plate, well, kind]
        height, width = page.shape[:2]
        tile_height, tile_width = page.tilelength, page.tilewidth
        columns = -(-width // tile_width)
        samples = page.samplesperpixel

        output = numpy.zeros((CROP_SIZE, CROP_SIZE, samples), page.dtype)
        for row in range(max(top, 0) // tile_height, (min(top + CROP_SIZE, height) - 1) // tile_height + 1):
            for column in range(max(left, 0) // tile_width, (min(left + CROP_SIZE, width) - 1) // tile_width + 1):
                index = row * columns + column
                offset, size = page.dataoffsets[index], page.databytecounts[index]
                if size == 0:
                    continue

                tile = page.decode(self.bytes[offset:offset + size], index)[0].reshape(tile_height, tile_width, samples)
                y0, y1 = max(top, row * tile_height), min(top + CROP_SIZE, (row + 1) * tile_height, height)
                x0, x1 = max(left, column * tile_width), min(left + CROP_SIZE, (column + 1) * tile_width, width)
                output[y0 - top:y1 - top, x0 - left:x1 - left] = tile[y0 - row * tile_height:y1 - row * tile_height, x0 - column * tile_width:x1 - column * tile_width]

        return output


class CellDataset(_DatasetBase[CellType]):
    """The cells of one directory (`train/` or `infer/`), optionally a subset of its rows.

    Crops are cut from the wells files when a cell is asked for. Sending the dataset to another process (a DataLoader
    worker) sends only the table and the paths: each process opens the files itself.
    """

    def __init__(
        self,
        directory: "str | Path",
        cell_type: "type[CellType]",
        rows: "npt.NDArray[numpy.intp] | None" = None,
        metadata: "pandas.DataFrame | None" = None,
        hidden_rows: "Mapping[tuple[str, str], int] | None" = None,
    ) -> None:
        """`rows`: a subset of the rows of `cells.csv`; `metadata`: those rows, when already read (then `rows` is
        required); `hidden_rows`: (plate, well) -> the image rows above which the targets are hidden (local test)."""
        self.directory = Path(directory)
        self.wells_directory = self.directory.parent / WELLS_DIRECTORY_NAME
        self.cell_type: "type[CellType]" = cell_type
        self.complete = rows is None  # every cell of the directory, in file order
        self.hidden_rows = dict(hidden_rows or {})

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
        self._conditions: list[int] = [int(condition) for condition in self.metadata["condition"]]
        self._tops = [int(round(y)) - CROP_SIZE // 2 for y in self.metadata["y"]]
        self._lefts = [int(round(x)) - CROP_SIZE // 2 for x in self.metadata["x"]]
        self._files: "dict[str, _WellsFile]" = {}
        self._embeddings: "_Embeddings | None" = None
        self._features: "pandas.DataFrame | None" = None

    @property
    def training(self) -> bool:
        return self.cell_type is TrainingCell

    @property
    def cell_ids(self) -> list[str]:
        return list(self._cell_ids)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_files"] = {}
        state["_embeddings"] = None
        state["_features"] = None
        return state

    @property
    def embeddings(self) -> "_Embeddings":
        """Channel name -> float32 [N, 384], in dataset order (training cells: 4 channels, cells to infer: the 2 inputs).

        A channel is opened when it is asked for. For a complete dataset it stays memory-mapped (read-only, nothing is
        loaded in memory); a subset copies its rows of that channel only.
        """
        if self._embeddings is None:
            self._embeddings = _Embeddings(self.directory / "embeddings", None if self.complete else self.rows, self.training)

        return self._embeddings

    @property
    def features(self) -> pandas.DataFrame:
        """Training cells only: the 23 handcrafted features of each cell, measured on its real channels, one row per
        cell in dataset order, indexed by `cell_id`."""
        if not self.training:
            raise AttributeError("the features are only given for the training cells")

        if self._features is None:
            table = pandas.read_parquet(self.directory / "features.parquet").set_index("cell_id")
            self._features = table.loc[self._cell_ids, list(FEATURE_NAMES)]

        return self._features

    def _file(self, name: str) -> _WellsFile:
        if name not in self._files:
            self._files[name] = _WellsFile(self.wells_directory / name)

        return self._files[name]

    def _position(self, key: "int | str") -> int:
        if isinstance(key, str):
            if key not in self._positions:
                raise KeyError(f"no cell {key!r} in this dataset")

            return self._positions[key]

        return range(len(self))[key]  # also checks the bounds and handles negative positions

    def cell_mask(self, key: "int | str") -> npt.NDArray[numpy.bool_]:
        """The cell mask alone, [256, 256] (reads only the labels)."""
        position = self._position(key)
        row = self.metadata.iloc[position]
        labels = self._file(row["file"]).window(row["plate"], row["well"], "labels", self._tops[position], self._lefts[position])
        return labels[..., 0] == row["label"]

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[CellType]:
        for position in range(len(self)):
            yield self[position]

    def __getitem__(self, key: "int | str") -> CellType:
        position = self._position(key)
        row = self.metadata.iloc[position]
        top, left = self._tops[position], self._lefts[position]
        file = self._file(row["file"])

        image = file.window(row["plate"], row["well"], "image", top, left)
        labels = file.window(row["plate"], row["well"], "labels", top, left)
        cell_mask = labels[..., 0] == row["label"]

        fields: dict[str, Any] = {
            "cell_id": self._cell_ids[position],
            "condition": self._conditions[position],
            "inputs": numpy.ascontiguousarray(image[..., :len(INPUTS)].transpose(2, 0, 1)).astype(numpy.float32) / 65535,
            "cell_mask": cell_mask,
            "nucleus_mask": cell_mask & (labels[..., 1] > 0),
        }

        if self.training:
            visible = file.window(row["plate"], row["well"], "visible", top, left)[..., 0] > 0
            hidden = self.hidden_rows.get((row["plate"], row["well"]))
            if hidden is not None:
                visible[:max(0, min(CROP_SIZE, hidden - top))] = False

            target = numpy.ascontiguousarray(image[..., len(INPUTS):].transpose(2, 0, 1)).astype(numpy.float32) / 65535
            fields["target"] = target * visible
            fields["visible"] = visible

        return self.cell_type(**fields)

    def __repr__(self) -> str:
        return f"CellDataset[{self.cell_type.__name__}](cells={len(self)}, directory={str(self.directory)!r})"


class _Embeddings(Mapping[str, "npt.NDArray[numpy.float32]"]):
    """Channel name -> embeddings, opened on first access."""

    def __init__(self, directory: Path, rows: "npt.NDArray[numpy.intp] | None", training: bool) -> None:
        # in a local test, the cells to infer are training cells: `infer()` must not see the embeddings of their targets
        self._paths = {path.stem: path for path in sorted(directory.glob("*.npy")) if training or path.stem in INPUTS}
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
    """Writes the three prediction files, one cell at a time, from any process.

    `write()` checks its arguments, sets the image to 0 outside the cell, and stores the cell in a spool directory next
    to the files, with a unique random name (`prediction_images.tar.spool-1a2b3c4d`), so a spool left by an interrupted
    run is never reused. Its files are created exclusively ("xb"): writing a cell twice fails, even from two processes.
    The images are compressed right away (about 2 ms per cell): the spool is never larger than the prediction.
    `close()` (runner side) reports the cells that were not written, then packs the others in sorted order and writes the
    two tables: the submission check refuses the files until every cell is there, but nothing written is lost.
    `discard()` (runner side) deletes the spool, whatever happened before.
    """

    def __init__(self, directory: "str | Path", dataset: "CellDataset[Any]") -> None:
        self.directory = Path(directory)
        self.dataset = dataset
        self.expected: frozenset[str] = frozenset(dataset.cell_ids)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.spool = Path(tempfile.mkdtemp(prefix=PREDICTION_IMAGES_FILE_NAME + SPOOL_INFIX, dir=self.directory))
        self._pid = os.getpid()

    def write(self, cell_id: str, image: Any, embedding: Any, features: Any) -> None:
        """Writes one cell to infer.

        - `image`: [2, 256, 256] BODIPY and MitoTracker, floats in counts / 65535 (like `target`) or uint16 counts; a
          torch tensor is accepted too. Pixels outside the cell are set to 0: only the cell is scored.
        - `embedding`: the DINOv2 embeddings of the predicted BODIPY and MitoTracker, [2, 384] (or a mapping
          {"BODIPY": [384], "MitoTracker": [384]}).
        - `features`: the 23 handcrafted features, [23] in `FEATURE_NAMES` order (or a mapping name -> value). NaN
          is allowed (a feature that cannot be measured), infinities are not.

        An image that is clearly in the wrong unit is refused, one that only looks like it gives a warning: see `_as_counts`.
        """
        if cell_id not in self.expected:
            raise KeyError(f"cell {cell_id!r} is not one of the cells to infer")

        # everything is checked before the first file is created: an invalid call must not leave a file behind
        counts = _as_counts(image, self.dataset.cell_mask(cell_id))
        vector = numpy.concatenate([_as_embedding(embedding).ravel(), _as_features(features)])

        try:
            with open(self.spool / f"{cell_id}{SUFFIX}", "xb") as file:
                file.write(_to_tiff_gz(counts))
        except FileExistsError:
            raise ValueError(f"cell {cell_id!r} was already written") from None

        with open(self.spool / f"{cell_id}.bin", "xb") as file:
            file.write(vector.astype("<f8").tobytes())

    def close(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("close() must be called by the process that created the writer")

        names = os.listdir(self.spool)
        images = {name.removesuffix(SUFFIX) for name in names if name.endswith(SUFFIX)}
        vectors = {name.removesuffix(".bin") for name in names if name.endswith(".bin")}
        stray = set(names) - {f"{name}{SUFFIX}" for name in images} - {f"{name}.bin" for name in vectors}
        if unknown := ((images | vectors) - self.expected) | stray:
            raise ValueError(f"unexpected files in the spool, for example {sorted(unknown)[:3]}")

        written = images & vectors
        cell_ids = sorted(written)
        if missing := self.expected - written:
            print(
                f"warning: {len(missing)} of {len(self.expected)} cells were not written, for example {sorted(missing)[:3]}: "
                "the files are written without them, and the submission check will refuse them",
                file=sys.stderr,
            )

        # cells with only one of their two files are not packed: the other file is deleted with the spool
        for name in os.listdir(self.spool):
            if name.removesuffix(SUFFIX).removesuffix(".bin") not in written:
                (self.spool / name).unlink()

        table = numpy.zeros((len(cell_ids), len(EMBEDDING_COLUMNS) + len(FEATURE_NAMES)))
        for row, cell_id in enumerate(cell_ids):
            table[row] = numpy.fromfile(self.spool / f"{cell_id}.bin", dtype="<f8")
        embedding = pandas.DataFrame(table[:, :len(EMBEDDING_COLUMNS)].astype(numpy.float32), columns=list(EMBEDDING_COLUMNS))
        embedding.insert(0, "cell_id", cell_ids)
        embedding.to_parquet(self.directory / PREDICTION_EMBEDDING_FILE_NAME, index=False)
        features = pandas.DataFrame(table[:, len(EMBEDDING_COLUMNS):], columns=list(FEATURE_NAMES))
        features.insert(0, "cell_id", cell_ids)
        features.to_parquet(self.directory / PREDICTION_FEATURES_FILE_NAME, index=False)

        empty = _to_tiff_gz(numpy.zeros(CROP_SHAPE, numpy.uint16))
        empty_count = 0
        with tarfile.open(self.directory / PREDICTION_IMAGES_FILE_NAME, "w") as tar:
            for cell_id in cell_ids:
                path = self.spool / f"{cell_id}{SUFFIX}"
                data = path.read_bytes()
                empty_count += data == empty

                info = tarfile.TarInfo(path.name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                path.unlink()

        if empty_count and empty_count == len(cell_ids):  # allowed: one can aim at the embedding leaderboard only
            print("warning: every image is 0: were decimal numbers converted to uint16 without multiplying them by 65535?", file=sys.stderr)

        for cell_id in cell_ids:
            (self.spool / f"{cell_id}.bin").unlink()

        self.spool.rmdir()

    def discard(self) -> None:
        shutil.rmtree(self.spool, ignore_errors=True)


def _to_tiff_gz(counts: npt.NDArray[numpy.uint16]) -> bytes:
    buffer = io.BytesIO()
    tifffile.imwrite(buffer, counts)  # uncompressed TIFF
    return gzip.compress(buffer.getvalue(), compresslevel=6, mtime=0)


def _to_numpy(value: Any) -> npt.NDArray[Any]:
    if hasattr(value, "detach"):  # a torch tensor, possibly on the GPU
        value = value.detach()

        if value.is_floating_point():
            value = value.float()  # numpy has no bfloat16

        value = value.cpu().numpy()

    return numpy.asarray(value)


def _as_counts(crop: Any, cell_mask: npt.NDArray[numpy.bool_]) -> npt.NDArray[numpy.uint16]:
    """The counts inside the cell, 0 outside. An image in the wrong unit would be scored without any other sign than a bad
    score, so it is refused. One that only looks like it (a dark cell can) gives a warning, with a fixed message so that it
    is shown once: stopping a long run on one cell would cost more than it saves. Only the pixels of the cell are checked,
    and a few of them can be far out of [0, 1]: they are clipped."""
    array = _to_numpy(crop)

    if array.shape != CROP_SHAPE:
        raise ValueError(f"image of shape {array.shape}, expected {CROP_SHAPE}")

    if array.dtype == numpy.uint16:
        values = array[:, cell_mask]
        if values.size and values.max() == 1:
            warnings.warn(
                "an image has only 0 and 1: raw counts go up to 65535. "
                "Were decimal numbers converted to uint16 without multiplying them by 65535? It is written as it is",
                stacklevel=3,
            )

        return array * cell_mask

    if not numpy.issubdtype(array.dtype, numpy.floating):
        raise TypeError(f"image of type {array.dtype}: expected floats (counts / 65535) or uint16 counts")

    values = array[:, cell_mask]
    if not numpy.isfinite(values).all():
        raise ValueError("image contains NaN or infinite values inside the cell")

    if values.size:
        low, high = float(values.min()), float(values.max())
        if ((values < -1) | (values > 2)).mean() > 0.01:
            raise ValueError(
                f"image with values from {low:.6g} to {high:.6g}: decimal numbers must be in counts / 65535, from 0 to 1. "
                "If these are raw counts, divide them by 65535, or round them and convert them to uint16"
            )
        if 0 < max(-low, high) < 0.5 / 65535:
            warnings.warn(
                "an image has values that all round to 0: decimal numbers must be in counts / 65535. "
                "Were they divided by 65535 twice? It is written as it is",
                stacklevel=3,
            )

    return numpy.round(numpy.clip(numpy.where(cell_mask, array, 0), 0, 1) * 65535).astype(numpy.uint16)


def _as_embedding(embedding: Any) -> npt.NDArray[numpy.float64]:
    if isinstance(embedding, Mapping):
        if set(embedding) != set(TARGETS):
            raise ValueError(f"embedding keys {sorted(embedding)}, expected {list(TARGETS)}")
        embedding = [_to_numpy(embedding[target]) for target in TARGETS]

    array = numpy.asarray([_to_numpy(part) for part in embedding] if isinstance(embedding, (list, tuple)) else _to_numpy(embedding), dtype=numpy.float64)
    if array.shape != (len(TARGETS), EMBEDDING_SIZE):
        raise ValueError(f"embedding of shape {array.shape}, expected {(len(TARGETS), EMBEDDING_SIZE)}")
    if not numpy.isfinite(array).all():
        raise ValueError("embedding contains NaN or infinite values")

    return array


def _as_features(features: Any) -> npt.NDArray[numpy.float64]:
    if isinstance(features, (Mapping, pandas.Series)):
        if set(features.keys()) != set(FEATURE_NAMES):
            missing, extra = set(FEATURE_NAMES) - set(features.keys()), set(features.keys()) - set(FEATURE_NAMES)
            raise ValueError(f"features: missing {sorted(missing)}, unexpected {sorted(extra)}")
        features = [features[name] for name in FEATURE_NAMES]

    array = numpy.asarray(_to_numpy(features), dtype=numpy.float64)
    if array.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"features of shape {array.shape}, expected {(len(FEATURE_NAMES),)}")
    if numpy.isinf(array).any():
        raise ValueError("features contain infinite values")

    return array


def _make_picklable(*classes: type) -> None:
    """Lets DataLoader workers send cells back, and other processes receive a dataset or a writer.

    The Crunch CLI executes this file without registering it as a module, so pickle cannot find its classes. They get a
    module of their own, with a new name each time: the CLI can load this file several times in one session, and the
    objects of each load must stay valid. This is enough for processes that are forked (the default on Linux up to
    Python 3.13), not for the new interpreters that Mac and Windows start.
    """
    module = types.ModuleType(f"_broad_liver_1_runner_{id(classes[0]):x}")
    for cls in classes:
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)

    sys.modules[module.__name__] = module


_make_picklable(Cell, TrainingCell, CellDataset, PredictionWriter)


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
    _delete_leftover_spools(prediction_directory_path)

    if context.force_first_train:
        context.execute(
            command="train",
            install_data_fuse="dangerously-keep-data-readable",
        )

    context.execute(
        command="infer",
        install_data_fuse="dangerously-keep-data-readable",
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
        "feature_models_directory_path": os.path.join(data_directory_path, FEATURE_MODELS_DIRECTORY_NAME),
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

        prediction_writer = PredictionWriter(prediction_directory_path, infer_dataset)

        try:
            smart_call(
                infer_function,
                default_values,
                {
                    "dataset": infer_dataset,
                    "prediction_writer": prediction_writer,
                },
            )

            prediction_writer.close()
        finally:
            prediction_writer.discard()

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

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
        hint = ""
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 <= value < 100:
            hint = f" For {value:g}%, write `{LOCAL_TEST_PERCENT_NAME} = {value / 100:g}`."

        raise ValueError(f"`{LOCAL_TEST_PERCENT_NAME}` is a share of the training cells, from 0 to 1 (1 excluded), but it is {value!r}.{hint}")

    return float(value)


def _split_local_test(
    dataset: CellDataset[TrainingCell],
    percent: float,
) -> "tuple[CellDataset[TrainingCell], CellDataset[Cell]]":
    """In each well, keeps aside the training cells of the top band that holds `percent` of them.

    Their pixels can show up in the crops of the cells kept for training: the targets are hidden there, down to
    half a crop below the band, so no pixel of a kept-aside cell is released.
    """
    keep: list[int] = []
    held: list[int] = []
    hidden_rows: dict[tuple[str, str], int] = {}

    for (plate, well), positions in dataset.metadata.groupby(["plate", "well"], sort=True).indices.items():
        ys = dataset.metadata["y"].to_numpy()[positions]
        count = int(round(len(positions) * percent))
        if count == 0:
            keep.extend(positions)
            continue

        order = positions[numpy.argsort(ys, kind="stable")]
        held.extend(order[:count])
        keep.extend(order[count:])
        hidden_rows[plate, well] = int(round(ys.max() if count == len(positions) else numpy.sort(ys)[count - 1])) + CROP_SIZE // 2 + 1

    keep, held = sorted(keep), sorted(held)
    return (
        CellDataset(dataset.directory, TrainingCell, dataset.rows[keep], dataset.metadata.iloc[keep], hidden_rows),
        CellDataset(dataset.directory, Cell, dataset.rows[held], dataset.metadata.iloc[held]),
    )


def _delete_leftover_spools(prediction_directory_path: str) -> None:
    """A killed run cannot delete its spool: `crunch push-prediction` would upload it with the prediction files."""

    for path in Path(prediction_directory_path).glob(f"{PREDICTION_IMAGES_FILE_NAME}{SPOOL_INFIX}*"):
        shutil.rmtree(path, ignore_errors=True)


def _check_prediction_directory(
    *,
    context: "RunnerContext",
    prediction_directory_path: str,
) -> None:
    # the method description of a prediction submission can already be there
    file_names = {name for name in os.listdir(prediction_directory_path) if name.casefold() != "method description.md"}

    missing = [name for name in PREDICTION_FILE_NAMES if name not in file_names]
    for name in missing:
        context.log(f"missing expected file in prediction directory: {name}", error=True)

    unexpected = sorted(file_names - set(PREDICTION_FILE_NAMES))
    for name in unexpected:
        context.log(f"unexpected file in prediction directory: {name}", error=True)

    if (missing or unexpected) and not context.is_local:
        sys.exit(1)
