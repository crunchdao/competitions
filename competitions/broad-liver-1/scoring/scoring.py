"""Scoring of broad-liver-1 (Part 1).

A prediction is three files (written by the runner's `PredictionWriter`):
  prediction_images.tar          one `<cell_id>.tif.gz` per cell to infer: an uncompressed uint16 TIFF [2, 256, 256]
  prediction_embedding.parquet   cell_id, BODIPY_0 .. BODIPY_383, MitoTracker_0 .. MitoTracker_383
  prediction_features.parquet    cell_id, then the 23 handcrafted features

Two leaderboards, each computed per cell and channel (BODIPY, MitoTracker), averaged over the cells, then over the two
channels:
  pixel-score      inside the cell mask, the mean of mae_score, rmse_score and cosine_score, each 0 for a trivial
                   prediction, 1 when exact, and negative when worse than trivial, down to PIXEL_SCORE_FLOOR (a cell
                   whose real crop is flat inside its mask has no cosine_score, as any constant is then exact)
  embedding-score  the mean of dino_centred (cosine of the submitted and real DINOv2 embeddings, after subtracting
                   the mean training embedding) and feature_cosine (cosine of the standardized submitted and real
                   handcrafted features of the channel; a cell whose real features of the channel are all missing is
                   left out of feature_cosine, as its cosine would be 0 whatever the prediction)
The real crops are cut to the cell (0 outside), and so are the real embeddings and features. The formulas are those of
Broad's `mlc4.scoring` and `mlc4.challenge`, written out here so the scorer only needs numpy and pandas.

The platform gives each target the weighted mean of its metrics marked `score` (the sub-scores, weight 1 each); the
aggregate metric named after the target is reported too, not counted.

The truth (organizer side):
  truth/cells.csv            every held-out cell: cell_id, split (val, test), and row, its row in the arrays below
                             (-1 for a cell that is not scored in this phase)

A prediction covers exactly the cells to infer of the phase (a code submission: the validation cells, or the test
cells in the out-of-sample phase after the deadline), or exactly every held-out cell (a prediction file, validation and
test: the submission phase scores its validation cells, the out-of-sample phase its test cells). The check reads the
cells to infer in infer/cells.csv, and every held-out cell in truth/cells.csv when it is given that file.
  truth/target.npy           uint16 [N, 2, 256, 256], the real BODIPY and MitoTracker of the scored cells, 0 outside
                             the cell
  truth/cell.npy             bool [N, 256, 256], their cell masks
  truth/embeddings.parquet   the real embeddings of the scored cells, as prediction_embedding.parquet
  truth/features.parquet     their real features, as prediction_features.parquet
  truth/reference.json       the training references: pixel medians and means, DINOv2 centers, feature standardizer

Scoring streams: the images are read from the TAR one by one and scored CHUNK_SIZE cells at a time against the truth
arrays, opened as memory maps, so the memory does not grow with the number of cells. The images are decompressed and
decoded by DECODE_WORKERS threads, and the pixel scores of the chunks computed by SCORING_WORKERS threads (zlib and NumPy
release the GIL); the results, and the first error reported, do not depend on their number. Only the two tables
(submitted and real embeddings and features) are read whole, and their scores are computed once, before the images.
"""

import collections
import json
import os
import struct
import tarfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple, TypedDict

import crunch.utils
import numpy
import numpy.typing as npt
import pandas
from crunch.api import Metric, Target
from crunch.unstructured import ScoredMetric
from crunch.unstructured.utils import delta_message

FloatArray = npt.NDArray[numpy.float64]
UInt16Array = npt.NDArray[numpy.uint16]
BoolArray = npt.NDArray[numpy.bool_]

PREDICTION_IMAGES_FILE_NAME = "prediction_images.tar"
PREDICTION_EMBEDDING_FILE_NAME = "prediction_embedding.parquet"
PREDICTION_FEATURES_FILE_NAME = "prediction_features.parquet"
PREDICTION_FILE_NAMES = frozenset({PREDICTION_IMAGES_FILE_NAME, PREDICTION_EMBEDDING_FILE_NAME, PREDICTION_FEATURES_FILE_NAME})
IGNORED_FILE_NAMES = frozenset({"method description.md"})

METRIC_COLUMNS_BY_TARGET: dict[str, dict[str, str]] = {  # target -> metric -> column of summary()
    "pixel-score": {
        "pixel-score": "pixel_score",
        "mae-score": "mae_score",
        "rmse-score": "rmse_score",
        "cosine-score": "cosine_score",
    },
    "embedding-score": {
        "embedding-score": "embedding_score",
        "dino-centred": "dino_centred",
        "feature-cosine": "feature_cosine",
    },
}
SUMMARY_COLUMNS = ("mae_score", "rmse_score", "cosine_score", "pixel_score", "dino_centred", "feature_cosine", "embedding_score")

TARGETS = ("BODIPY", "MitoTracker")
CROP_SIZE = 256
EMBEDDING_SIZE = 384
FEATURES: dict[str, tuple[str, ...]] = {
    "BODIPY": (
        "Unmix_BODIPY_Cyto_Mean", "Unmix_LD_AreaFractionCyto", "Thr_BODIPY_BrightAreaFrac_Cyto", "Thr_LD_MeanArea_um2",
        "LD_Area_um2_p90", "Unmix_LD_LargeAreaFraction", "LD_CountPer100um2Cyto", "Thr_LD_Count", "NucLipid_AreaFrac",
    ),
    "MitoTracker": (
        "Cytoplasm_MitoTracker_Intensity_MeanIntensity", "Mito_CV_cyto", "Cytoplasm_MitoTracker_Granularity_1",
        "Cytoplasm_MitoTracker_Granularity_2", "Cytoplasm_MitoTracker_Granularity_3",
        "Cytoplasm_MitoTracker_Granularity_4", "Cell_MitoTracker_Intensity_MassDisplacement", "v2_Mito_AreaFractionCyto",
        "v2_Mito_FragmentCountPer100um2Cyto", "v2_Mito_FragmentArea_um2_mean", "v2_Mito_LargestFragmentShare",
        "v2_Mito_SkeletonLengthPerFragment_um", "v2_Mito_BranchPerFragment", "v2_Mito_Elongation_mean",
    ),
}
FEATURE_NAMES = FEATURES["BODIPY"] + FEATURES["MitoTracker"]
EMBEDDING_COLUMNS = tuple(f"{target}_{index}" for target in TARGETS for index in range(EMBEDDING_SIZE))
ZERO_IF_MISSING = ("Thr_LD_", "LD_Area", "Unmix_LD_", "NucLipid")  # no droplet means 0
PIXEL_WEIGHTS: dict[str, float] = {"mae_score": 1 / 3, "rmse_score": 1 / 3, "cosine_score": 1 / 3}
PIXEL_SCORE_FLOOR = -1.0  # a part score worse than its trivial reference goes below 0, down to this (twice its error)
EMBEDDING_WEIGHTS: dict[str, float] = {"dino_centred": 0.5, "feature_cosine": 0.5}

SUFFIX = ".tif.gz"
PAGE_BYTES = CROP_SIZE * CROP_SIZE * 2
IMAGE_BYTES = len(TARGETS) * PAGE_BYTES
MAX_TIFF_BYTES = IMAGE_BYTES + 4096  # the pixels and a few headers
MAX_MEMBER_BYTES = 288 * 1024  # gzip of incompressible pixels is a little larger than the pixels
SCORING_WORKERS = max(1, min(4, os.cpu_count() or 1))  # threads computing the pixel scores
DECODE_WORKERS = max(1, min(8, os.cpu_count() or 1))  # threads decompressing and decoding the images
DECODE_WINDOW = 8 * DECODE_WORKERS  # images read ahead of the one yielded: at most ~0.5 MB each
CHUNK_SIZE = 125  # cells per chunk: the float64 temporaries take about 5 MB per cell, so 4 chunks in flight take ~2.5 GB

# TIFF tags read by _decode_tiff
TAG_IMAGE_WIDTH, TAG_IMAGE_LENGTH, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION = 256, 257, 258, 259
TAG_STRIP_OFFSETS, TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_SAMPLE_FORMAT = 273, 277, 279, 339
TIFF_SHORT, TIFF_LONG = 3, 4


class FittedStandardizer(TypedDict):
    """features_v21.Standardizer.to_dict()"""
    names: list[str]
    offset: list[float | None]
    median: list[float]
    scale: list[float]


class Reference(TypedDict):
    """truth/reference.json"""
    targets: list[str]
    pixel: dict[str, tuple[float, float]]  # channel -> (training median, training mean), in counts / 65535
    dino_model: str
    dino_center: dict[str, list[float]]  # channel -> mean training embedding
    dino_limits: dict[str, tuple[float, float]]
    standardizer: FittedStandardizer


class TiffTag(TypedDict):
    kind: int
    count: int
    value: int


class ParticipantVisibleError(Exception):
    """Errors shown to the participant."""


class CellSets(NamedTuple):
    """The cells a prediction may cover: exactly `required`, the cells to infer of this phase (what a code submission
    predicts: the validation cells, or the test cells after the deadline), or exactly `allowed`, every held-out cell
    (what a prediction file covers: validation and test, scored on the validation cells, then on the test cells)."""
    required: frozenset[str]
    allowed: frozenset[str]

    def ensure(self, label: str, found: set[str]) -> None:
        """`found` must already be a subset of `allowed`."""
        if found == self.required or found == self.allowed:
            return

        expected = self.required if found <= self.required else self.allowed
        missing = sorted(expected - found)
        hint = "" if expected is self.required else " (a prediction file covers every validation and test cell)"
        raise ParticipantVisibleError(f"{label}: {len(missing)} cells missing, for example {missing[:3]}{hint}")


tracer = crunch.utils.Tracer()


def check(
    prediction_directory_path: str,
    data_directory_path: str,
) -> None:
    with tracer.log("Ensure files"):
        difference = delta_message(
            PREDICTION_FILE_NAMES,
            {name for name in os.listdir(prediction_directory_path) if name.casefold() not in IGNORED_FILE_NAMES},
        )

        if difference:
            raise ParticipantVisibleError(f"Prediction files are not valid: {difference}")

    with tracer.log("Load the cells to infer"):
        cells = pandas.read_csv(os.path.join(data_directory_path, "infer", "cells.csv"), usecols=["cell_id"])
        required = frozenset(cells["cell_id"].astype(str))

        # every held-out cell (validation and test), when the check is given the truth's list of cells
        held_out_path = os.path.join(data_directory_path, "truth", "cells.csv")
        allowed = required
        if os.path.exists(held_out_path):
            allowed = frozenset(pandas.read_csv(held_out_path, usecols=["cell_id"])["cell_id"].astype(str))
            if not required <= allowed:
                raise ValueError("truth/cells.csv does not list every cell to infer")

        cell_sets = CellSets(required, allowed)

    with tracer.log("Check the embeddings"):
        _read_embeddings(os.path.join(prediction_directory_path, PREDICTION_EMBEDDING_FILE_NAME), cell_sets)

    with tracer.log("Check the features"):
        _read_features(os.path.join(prediction_directory_path, PREDICTION_FEATURES_FILE_NAME), cell_sets)

    with tracer.log("Check the images"):
        count = 0
        for _ in read_images(os.path.join(prediction_directory_path, PREDICTION_IMAGES_FILE_NAME), cell_sets):
            count += 1

        print(f"{count} images are valid")


def score(
    prediction_directory_path: str,
    data_directory_path: str,
    target_and_metrics: Sequence[tuple[Target, Sequence[Metric]]],
) -> dict[int, ScoredMetric]:
    table = score_per_cell(prediction_directory_path, os.path.join(data_directory_path, "truth"))
    scores = summary(table)
    print(scores.to_string())
    overall = scores["overall"]

    # every metric the platform asks for, by name: the sub-scores (counted in the target) and the aggregate (shown)
    results: dict[int, ScoredMetric] = {}
    for target, metrics in target_and_metrics:
        columns = METRIC_COLUMNS_BY_TARGET.get(target.name)
        if columns is None:
            raise ValueError(f"unknown target {target.name}")

        for metric in metrics:
            column = columns.get(metric.name)
            if column is None:
                raise ValueError(f"unknown metric {metric.name} of target {target.name}")

            results[metric.id] = ScoredMetric(value=float(overall[column]))

    return results


def score_per_cell(prediction_directory_path: str, truth_directory_path: str) -> pandas.DataFrame:
    """One row per scored cell and channel: the part scores and the two leaderboard scores."""

    with tracer.log("Load the truth"):
        cells = pandas.read_csv(os.path.join(truth_directory_path, "cells.csv"), usecols=["cell_id", "row"])
        cells["cell_id"] = cells["cell_id"].astype(str)
        truth_row: dict[str, int] = {
            cell_id: int(row) for cell_id, row in zip(cells["cell_id"], cells["row"]) if row >= 0
        }
        cell_sets = CellSets(frozenset(truth_row), frozenset(cells["cell_id"]))

        true_images: UInt16Array = numpy.load(os.path.join(truth_directory_path, "target.npy"), mmap_mode="r")
        true_cells: BoolArray = numpy.load(os.path.join(truth_directory_path, "cell.npy"), mmap_mode="r")
        if len(true_images) != len(truth_row) or len(true_cells) != len(truth_row):
            raise ValueError(f"truth: {len(truth_row)} scored cells, but {len(true_images)} targets and {len(true_cells)} masks")

        with open(os.path.join(truth_directory_path, "reference.json")) as file:
            reference: Reference = json.load(file)

        true_embedding = pandas.read_parquet(os.path.join(truth_directory_path, "embeddings.parquet")).set_index("cell_id")
        true_features = pandas.read_parquet(os.path.join(truth_directory_path, "features.parquet")).set_index("cell_id")

    with tracer.log("Load the submitted tables"):
        embedding = _read_embeddings(os.path.join(prediction_directory_path, PREDICTION_EMBEDDING_FILE_NAME), cell_sets)
        features = _read_features(os.path.join(prediction_directory_path, PREDICTION_FEATURES_FILE_NAME), cell_sets)

    with tracer.log("Score the embeddings and the features"):
        embedding_scores = _embedding_scores(truth_row, embedding, features, true_embedding, true_features, reference)

    parts: list[pandas.DataFrame] = []

    def score_pixels(cell_ids: list[str], images: UInt16Array) -> list[pandas.DataFrame]:
        """The scores of a chunk, one table per channel. Runs in a worker thread: NumPy (it releases the GIL in the
        array operations) on the shared read-only memory maps and score arrays; no pandas lookup in the shared tables."""
        rows = numpy.array([truth_row[cell_id] for cell_id in cell_ids])
        order = numpy.argsort(rows)  # a memory map reads faster in row order
        cell_ids, images, rows = [cell_ids[i] for i in order], images[order], rows[order]
        target, cell = numpy.asarray(true_images[rows]), numpy.asarray(true_cells[rows])

        tables: list[pandas.DataFrame] = []
        for channel, name in enumerate(TARGETS):
            median, mean = reference["pixel"][name]
            table = pandas.DataFrame(pixel_scores_per_cell(images[:, channel], target[:, channel], cell, median, mean))
            table.insert(0, "channel", name)
            table.insert(0, "cell_id", cell_ids)
            table["pixel_score"] = _weighted(table, PIXEL_WEIGHTS)

            dino_centred, feature_cosine = embedding_scores[name]
            table["dino_centred"] = dino_centred[rows]
            table["feature_cosine"] = feature_cosine[rows]
            table["embedding_score"] = _weighted(table, EMBEDDING_WEIGHTS)
            tables.append(table)
        return tables

    # the images are read here (and decoded by read_images' threads), and each chunk is scored by one of
    # SCORING_WORKERS threads; at most SCORING_WORKERS chunks are in flight (plus the one being read), and their results
    # are collected in the order of the chunks, so the table is the same as with one thread
    with tracer.log("Score the images, while reading them"), ThreadPoolExecutor(SCORING_WORKERS) as pool:
        pending: collections.deque[Future[list[pandas.DataFrame]]] = collections.deque()

        def submit(cell_ids: list[str], images: list[UInt16Array]) -> None:
            pending.append(pool.submit(score_pixels, cell_ids, numpy.stack(images)))
            while len(pending) > SCORING_WORKERS:
                parts.extend(pending.popleft().result())

        # the images of the cells not scored in this phase (the test cells of a prediction file, during the submission
        # phase) are not decompressed: the check, which runs before, has already read them whole
        images_path = os.path.join(prediction_directory_path, PREDICTION_IMAGES_FILE_NAME)
        chunk_ids: list[str] = []
        chunk_images: list[UInt16Array] = []
        for cell_id, image in read_images(images_path, cell_sets, wanted=frozenset(truth_row)):
            chunk_ids.append(cell_id)
            chunk_images.append(image)
            if len(chunk_ids) == CHUNK_SIZE:
                submit(chunk_ids, chunk_images)
                chunk_ids, chunk_images = [], []

        if chunk_ids:
            submit(chunk_ids, chunk_images)

        while pending:
            parts.extend(pending.popleft().result())

    if sum(len(part) for part in parts) != len(truth_row) * len(TARGETS):
        raise ValueError("not every scored cell was scored")

    return pandas.concat(parts, ignore_index=True)


def summary(table: pandas.DataFrame) -> pandas.DataFrame:
    """Mean of each score over the cells (a NaN is left out), per channel and overall (the mean of the channels). The
    two leaderboard scores are the weighted means of their part scores' means, as the platform computes its targets
    (a cell left out of one part score still counts in the others)."""
    per_channel = table.groupby("channel")[list(SUMMARY_COLUMNS)].mean()
    per_channel["pixel_score"] = _weighted(per_channel, PIXEL_WEIGHTS)
    per_channel["embedding_score"] = _weighted(per_channel, EMBEDDING_WEIGHTS)
    return pandas.concat([per_channel.T, per_channel.mean().rename("overall")], axis=1)


def pixel_scores_per_cell(
    pred: UInt16Array,
    true: UInt16Array,
    cell: BoolArray,
    median: float,
    mean: float,
) -> dict[str, FloatArray]:
    """Pixel metrics of each cell over its own mask, in units of 65535 counts, each [N] in [PIXEL_SCORE_FLOOR, 1] (NaN
    for an empty mask): mae_score = 1 - MAE / MAE of predicting the median, rmse_score = 1 - RMSE / RMSE of predicting
    the mean, cosine_score = (cos - cos_ref) / (1 - cos_ref) with cos_ref the cosine of any constant (NaN where the real
    crop is flat inside the mask, since every constant is then exact). A part is negative when worse than its
    reference; the floor bounds what one cell with a tiny reference error weighs in the mean over the cells.

    pred, true: [N, S, S] counts; cell: [N, S, S]; median, mean: of the training pixels, in counts / 65535.

    Only the pixels of the masks are read (a cell covers about 14% of its crop): they are taken out cell after cell,
    then summed per cell."""
    cell = numpy.asarray(cell, dtype=bool)  # a mask, never indices
    n = cell.sum((1, 2))
    p = pred[cell].astype(numpy.float64) / 65535
    t = true[cell].astype(numpy.float64) / 65535
    starts = numpy.concatenate([[0], numpy.cumsum(n)[:-1]])
    nonempty = n > 0

    def total(x: FloatArray) -> FloatArray:
        """The sum of each cell's pixels of x, [N] (0 for an empty mask)."""
        out = numpy.zeros(len(n))
        if x.size:
            out[nonempty] = numpy.add.reduceat(x, starts[nonempty])
        return out

    flat = numpy.zeros(len(n), dtype=bool)
    if t.size:
        flat[nonempty] = numpy.maximum.reduceat(t, starts[nonempty]) == numpy.minimum.reduceat(t, starts[nonempty])

    def clip(x: FloatArray) -> FloatArray:
        return numpy.clip(x, PIXEL_SCORE_FLOOR, 1)

    with numpy.errstate(divide="ignore", invalid="ignore"):
        d = p - t
        mae, rmse = total(numpy.abs(d)) / n, numpy.sqrt(total(d * d) / n)
        norm_p, norm_t = numpy.sqrt(total(p * p)), numpy.sqrt(total(t * t))
        cos = total(p * t) / numpy.maximum(norm_p * norm_t, 1e-12)
        cos_ref = total(t) / numpy.maximum(numpy.sqrt(n) * norm_t, 1e-12)  # any constant prediction
        return {
            "mae_score": clip(1 - mae / (total(numpy.abs(t - median)) / n)),
            "rmse_score": clip(1 - rmse / numpy.sqrt(total((t - mean) ** 2) / n)),
            "cosine_score": numpy.where(flat, numpy.nan, clip((cos - cos_ref) / (1 - cos_ref))),
        }


def cosine_per_cell(pred: FloatArray, true: FloatArray, center: "FloatArray | None" = None) -> FloatArray:
    """Cosine of each row of pred with the same row of true, [N]; `center` is subtracted first."""
    if center is not None:
        pred, true = pred - center, true - center

    den = numpy.linalg.norm(pred, axis=1) * numpy.linalg.norm(true, axis=1)
    return (pred * true).sum(1) / numpy.maximum(den, 1e-12)


def _embedding_scores(
    truth_row: Mapping[str, int],
    embedding: pandas.DataFrame,
    features: pandas.DataFrame,
    true_embedding: pandas.DataFrame,
    true_features: pandas.DataFrame,
    reference: Reference,
) -> dict[str, tuple[FloatArray, FloatArray]]:
    """Channel -> (dino_centred, feature_cosine) of every scored cell, [N] each, indexed by the cell's truth row."""
    cell_ids = list(truth_row)
    rows = numpy.fromiter(truth_row.values(), numpy.int64, len(truth_row))
    standardizer = _Standardizer(reference["standardizer"])

    scores: dict[str, tuple[FloatArray, FloatArray]] = {}
    for name in TARGETS:
        columns = [f"{name}_{index}" for index in range(EMBEDDING_SIZE)]
        dino_centred = numpy.full(len(rows), numpy.nan)
        dino_centred[rows] = cosine_per_cell(
            embedding.loc[cell_ids, columns].to_numpy(numpy.float64),
            true_embedding.loc[cell_ids, columns].to_numpy(numpy.float64),
            numpy.asarray(reference["dino_center"][name], numpy.float64),
        )

        names = FEATURES[name]
        true_standardized = standardizer(true_features.loc[cell_ids, list(names)].to_numpy(numpy.float64), names)
        cosine = cosine_per_cell(standardizer(features.loc[cell_ids, list(names)].to_numpy(numpy.float64), names), true_standardized)
        # a cell whose real features of this channel are all missing has an all-zero standardized vector: its cosine
        # would be 0 whatever the prediction, so it is left out of the feature score (NaN, skipped by the means); its
        # other scores count as usual
        cosine[~(true_standardized != 0).any(axis=1)] = numpy.nan
        feature_cosine = numpy.full(len(rows), numpy.nan)
        feature_cosine[rows] = cosine

        scores[name] = (dino_centred, feature_cosine)

    return scores


class _Standardizer:
    """Broad's feature transform (features_v21.Standardizer), fitted on reference cells: a skewed feature becomes
    log(x + offset), then a robust z-score clipped to +-8; a missing value becomes the median (z = 0), and a droplet
    feature with no droplet becomes 0 first."""

    def __init__(self, fitted: FittedStandardizer) -> None:
        self.index: dict[str, int] = {name: i for i, name in enumerate(fitted["names"])}
        self.offset: list[float | None] = list(fitted["offset"])
        self.median: FloatArray = numpy.asarray(fitted["median"], numpy.float64)
        self.scale: FloatArray = numpy.asarray(fitted["scale"], numpy.float64)

    def __call__(self, x: FloatArray, names: Sequence[str]) -> FloatArray:
        """x: [N, F] raw features, in the order of `names`; returns the [N, F] standardized values."""
        x = numpy.where(numpy.isfinite(x), x, numpy.nan)

        columns: list[FloatArray] = []
        for j, name in enumerate(names):
            i, value = self.index[name], x[:, j]
            if name.startswith(ZERO_IF_MISSING):
                value = numpy.nan_to_num(value, nan=0.0)

            offset = self.offset[i]
            if offset is not None:
                with numpy.errstate(invalid="ignore"):
                    value = numpy.log(value + offset)

            columns.append((value - self.median[i]) / self.scale[i])

        return numpy.nan_to_num(numpy.clip(numpy.stack(columns, 1), -8, 8), nan=0.0)


def _weighted(scores: pandas.DataFrame, weights: Mapping[str, float]) -> "pandas.Series[float]":
    """The weighted mean of the columns; a NaN is left out and the others reweighted (NaN only if all are)."""
    present = {key: scores[key].notna() for key in weights}
    total = sum((weight * present[key] for key, weight in weights.items()), pandas.Series(0.0, index=scores.index))
    weighted = sum((weight * scores[key].fillna(0.0) for key, weight in weights.items()), pandas.Series(0.0, index=scores.index))
    return weighted / total.where(total > 0)


def _read_embeddings(path: str, cell_sets: CellSets) -> pandas.DataFrame:
    """The submitted embeddings, indexed by cell_id, after checking every cell and column."""
    table = _read_table(path, "embedding", cell_sets, EMBEDDING_COLUMNS)
    if not numpy.isfinite(table.to_numpy(numpy.float64)).all():
        raise ParticipantVisibleError("embedding: NaN or infinite values")

    return table


def _read_features(path: str, cell_sets: CellSets) -> pandas.DataFrame:
    """The submitted features, indexed by cell_id; NaN is allowed (0 for the droplet features of ZERO_IF_MISSING, the median for the others), infinities are not."""
    table = _read_table(path, "features", cell_sets, FEATURE_NAMES)
    if numpy.isinf(table.to_numpy(numpy.float64)).any():
        raise ParticipantVisibleError("features: infinite values")

    return table


def _read_table(path: str, label: str, cell_sets: CellSets, columns: Sequence[str]) -> pandas.DataFrame:
    """A submitted table with `cell_id` and exactly `columns`, one numeric row per cell of one of the `cell_sets`,
    indexed by cell_id."""
    try:
        table = pandas.read_parquet(path)
    except Exception as error:
        raise ParticipantVisibleError(f"{label}: not a valid Parquet file ({error.__class__.__name__})") from None

    difference = delta_message({"cell_id", *columns}, {str(column) for column in table.columns})
    if difference:
        raise ParticipantVisibleError(f"{label}: columns do not match: {difference}")
    if len(table.columns) != len(columns) + 1:
        raise ParticipantVisibleError(f"{label}: duplicated columns")

    cell_ids = table["cell_id"].astype(str)
    duplicated = cell_ids.duplicated()
    if duplicated.any():
        raise ParticipantVisibleError(f"{label}: duplicated cell_id, for example {cell_ids[duplicated].iloc[:3].tolist()}")

    unknown = sorted(set(cell_ids) - cell_sets.allowed)
    if unknown:
        raise ParticipantVisibleError(f"{label}: {len(unknown)} cell_id are not cells to infer, for example {unknown[:3]}")
    cell_sets.ensure(label, set(cell_ids))

    for column in columns:
        if not pandas.api.types.is_numeric_dtype(table[column]) or pandas.api.types.is_bool_dtype(table[column]):
            raise ParticipantVisibleError(f"{label}: column `{column}` is not numeric")

    table = table.set_index(cell_ids)[list(columns)]
    table.index.name = "cell_id"
    return table


def read_images(path: str, cell_sets: CellSets, wanted: "frozenset[str] | None" = None) -> Iterator[tuple[str, UInt16Array]]:
    """Reads `prediction_images.tar` without trusting it: every size is checked before decompressing or decoding.

    Yields (cell_id, [2, 256, 256] counts), then fails if the cells are not exactly one of the `cell_sets`. With
    `wanted`, only those cells are decompressed and yielded; the header of every member is still checked.

    The members are read and their headers checked here, in order; DECODE_WORKERS threads decompress and decode them.
    The images are yielded in the order of the archive, and an error is raised only after the images before it, so the
    first invalid file reported is the same as when decoding one by one."""
    seen: set[str] = set()

    try:
        tar = tarfile.open(path, "r:")  # "r:": the archive itself must not be compressed
    except tarfile.TarError:
        raise ParticipantVisibleError(f"{PREDICTION_IMAGES_FILE_NAME}: not an uncompressed TAR archive") from None

    with tar, ThreadPoolExecutor(DECODE_WORKERS) as pool:
        pending: collections.deque[Future[tuple[str, UInt16Array]]] = collections.deque()
        members = iter(tar)
        try:
            while True:
                try:
                    member = next(members, None)
                    if member is None:
                        break
                    cell_id, data = _read_member(tar, member, cell_sets, seen, wanted)
                except Exception as error:  # raised in its turn, after the images before it
                    failed: Future[tuple[str, UInt16Array]] = Future()
                    failed.set_exception(error)
                    pending.append(failed)
                    break

                if data is None:
                    continue  # not wanted: its header is checked, its content is not read

                pending.append(pool.submit(_decode_member, cell_id, data))
                while len(pending) > DECODE_WINDOW:
                    yield pending.popleft().result()

            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    cell_sets.ensure("images", seen)


def _read_member(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
    cell_sets: CellSets,
    seen: set[str],
    wanted: "frozenset[str] | None",
) -> tuple[str, "bytes | None"]:
    """(cell_id, compressed bytes) of a member, after checking its name and its size in the TAR header; the bytes are
    None, and not read, for a cell that is not `wanted`."""
    name = member.name
    if not member.isreg():
        raise ParticipantVisibleError(f"{name!r}: not a regular file")
    if "/" in name or not name.endswith(SUFFIX) or name[:-len(SUFFIX)] not in cell_sets.allowed:
        raise ParticipantVisibleError(f"{name!r}: not named after a cell to infer")

    cell_id = name[:-len(SUFFIX)]
    if cell_id in seen:
        raise ParticipantVisibleError(f"{name!r}: present twice")
    seen.add(cell_id)

    # 1. the compressed size, from the TAR header, before reading the file
    if member.size > MAX_MEMBER_BYTES:
        raise ParticipantVisibleError(f"{name!r}: {member.size} bytes, more than {MAX_MEMBER_BYTES}")
    if wanted is not None and cell_id not in wanted:
        return cell_id, None
    file = tar.extractfile(member)
    if file is None:
        raise ParticipantVisibleError(f"{name!r}: cannot be read")

    return cell_id, file.read()


def _decode_member(cell_id: str, data: bytes) -> tuple[str, UInt16Array]:
    """(cell_id, [2, 256, 256] counts) of a member's compressed bytes. Runs in a worker thread."""
    name = cell_id + SUFFIX

    # 2. decompress with a hard cap; a single gzip stream only
    decompressor = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        raw = decompressor.decompress(data, MAX_TIFF_BYTES + 1)
    except zlib.error:
        raise ParticipantVisibleError(f"{name!r}: not a gzip file") from None
    if len(raw) > MAX_TIFF_BYTES or not decompressor.eof or decompressor.unconsumed_tail or decompressor.unused_data:
        raise ParticipantVisibleError(f"{name!r}: not a single gzip stream of at most {MAX_TIFF_BYTES} bytes")

    # 3. the TIFF: two uncompressed uint16 pages of 256 x 256
    try:
        image = _decode_tiff(raw)
    except (ValueError, struct.error) as error:
        raise ParticipantVisibleError(f"{name!r}: {error}") from None

    return cell_id, image


def _decode_tiff(raw: bytes) -> UInt16Array:
    """[2, 256, 256] uint16 from a little-endian classic TIFF of two uncompressed grayscale pages (what tifffile writes
    for such an array); nothing else is accepted. Raises ValueError (or struct.error) on anything else."""
    if raw[:4] != b"II*\x00":
        raise ValueError("not a little-endian TIFF")

    # each page is copied once, straight into the result: this runs while holding the GIL
    image = numpy.empty((len(TARGETS), CROP_SIZE, CROP_SIZE), "<u2")
    view = memoryview(raw)
    page = 0
    offset: int = struct.unpack_from("<I", raw, 4)[0]
    while offset:
        if page == len(TARGETS):
            raise ValueError(f"more than {len(TARGETS)} pages")

        count: int = struct.unpack_from("<H", raw, offset)[0]
        tags: dict[int, TiffTag] = {}
        for i in range(count):
            tag, kind, number, value = struct.unpack_from("<HHII", raw, offset + 2 + 12 * i)
            if kind == TIFF_SHORT and number == 1:  # a SHORT stored in the value field
                value &= 0xFFFF
            tags[tag] = TiffTag(kind=kind, count=number, value=value)
        offset = struct.unpack_from("<I", raw, offset + 2 + 12 * count)[0]

        if (_tiff_scalar(tags, TAG_IMAGE_WIDTH), _tiff_scalar(tags, TAG_IMAGE_LENGTH)) != (CROP_SIZE, CROP_SIZE):
            raise ValueError("pages must be 256 x 256")
        if (
            _tiff_scalar(tags, TAG_BITS_PER_SAMPLE) != 16
            or _tiff_scalar(tags, TAG_SAMPLES_PER_PIXEL, default=1) != 1
            or _tiff_scalar(tags, TAG_SAMPLE_FORMAT, default=1) != 1
        ):
            raise ValueError("pages must be uint16 grayscale")
        if _tiff_scalar(tags, TAG_COMPRESSION, default=1) != 1:
            raise ValueError("the TIFF must not be compressed")

        strips = _tiff_array(raw, tags, TAG_STRIP_OFFSETS)
        sizes = _tiff_array(raw, tags, TAG_STRIP_BYTE_COUNTS)
        if len(strips) != len(sizes):
            raise ValueError("invalid strips")

        out = image[page].reshape(-1).view(numpy.uint8)
        position = 0
        for start, size in zip(strips, sizes):
            length = max(0, min(start + size, len(raw)) - start)  # as a slice of raw: a strip past the end is cut short
            if position + length > PAGE_BYTES:
                raise ValueError("invalid strips")
            out[position:position + length] = numpy.frombuffer(view[start:start + length], numpy.uint8)
            position += length
        if position != PAGE_BYTES:
            raise ValueError("invalid strips")
        page += 1

    if page != len(TARGETS):
        raise ValueError(f"expected {len(TARGETS)} pages, found {page}")

    return image.astype(numpy.uint16, copy=False)


def _tiff_scalar(tags: Mapping[int, TiffTag], tag: int, default: "int | None" = None) -> int:
    """The single value of a tag; `default` when it is absent (required when None)."""
    entry = tags.get(tag)
    if entry is None:
        if default is None:
            raise ValueError(f"TIFF tag {tag} missing")
        return default

    if entry["count"] != 1:
        raise ValueError(f"TIFF tag {tag} must have one value")

    return entry["value"]


def _tiff_array(raw: bytes, tags: Mapping[int, TiffTag], tag: int) -> list[int]:
    """The SHORT or LONG values of a tag, stored in its value field when they fit in 4 bytes, else at that offset."""
    entry = tags.get(tag)
    if entry is None:
        raise ValueError(f"TIFF tag {tag} missing")

    size = {TIFF_SHORT: 2, TIFF_LONG: 4}.get(entry["kind"])
    count = entry["count"]
    if size is None or count < 1 or count > CROP_SIZE:
        raise ValueError(f"TIFF tag {tag}: invalid type or count")

    layout = "<" + ("I" if size == 4 else "H") * count
    if count * size <= 4:
        return list(struct.unpack_from(layout, struct.pack("<I", entry["value"])))

    return list(struct.unpack_from(layout, raw, entry["value"]))
