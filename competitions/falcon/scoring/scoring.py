"""
Falcon: the total wealth the tracker would have made as one more player of the 2025 game, the whole game simulated
with the live wealth mechanism (birdgame 0.3.1, `birdgame/wealth/wealth_mechanism.py`, and the live prizes; checked
tick by tick on the game's audit); and, for information, its mean log-likelihood.

A density given at a tick is resolved at the first later tick whose time is at least `HORIZON_SECONDS` later, with the
dove's location there (the game's quarantine); the game time restarts with the game (it goes back by more than
`RESTART_BACKWARD_SECONDS`), so nothing is resolved across a restart. The likelihood is `densitypdf.density_pdf`
(>= 0.1.4: mixture weights normalized, as the live game), non-finite values replaced by 0.

Total wealth (`field.npy`: per tick, the blended EWMA of each 2025 player paid there, from the game's audit):
- every player, the 2025 ones and this one, has its own wealth, from `INITIAL_WEALTH` (the game reset every player at
  the window's start): what this player takes from a pot comes out of the 2025 players' wealth, as it would have live;
- a player participates with a density answered within `LATE_THRESHOLD_NANOSECONDS`; a missing, failed or late answer
  sits the tick out (no investment, no payout, no EWMA update), as in the live game (an invalid density participates,
  with a likelihood of 0);
- the blended EWMA of log(likelihood + `LIKELIHOOD_EPSILON`) (`ALPHA_SHORT`, `ALPHA_LONG`, `SHORT_WEIGHT`) warms up for
  `WARM_UP_TICKS` after the start and after each game restart, before the player is paid;
- at each tick where the 2025 players were paid, every participant invests `INVESTMENT_FRACTION` of its wealth, the
  pot is inflated by `INFLATION_BASIS_POINTS` and shared in proportion to exp(blended EWMA);
- every `PRIZE_FREQUENCY_TICKS`, a wealth above `THRESHOLD_WEALTH` pays a prize (`prize_of`);
- the score is the gain of total wealth (the wealth left plus the prizes) over `INITIAL_WEALTH`; the 2025 players'
  scores are the same simulation without this player (it reproduces their recorded gains: Spearman 0.999).

Log-likelihood: the mean of log(likelihood + 1e-8) over the ticks the player answered (resolved, within the time
limit; an invalid density counts as a likelihood of 0), as the 2025 players' scores: the mean over the ticks they
were scored on.
"""

import json
import math
import os
from importlib.metadata import version
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy
import pyarrow.parquet
from crunch.api import Metric, Target
from crunch.unstructured import ScoredMetric
from crunch.utils import Tracer

TICKS_FILE_NAME = "ticks.bin"
FIELD_FILE_NAME = "field.npy"
PREDICTION_FILE_NAME = "prediction.parquet"
DENSITY_BATCH_SIZE = 100_000  # the runner writes row groups of this size: about 160 MB of JSON for the heaviest ones
FIELD_CHUNK_TICKS = 50_000  # the field is read this many ticks at a time (about 55 MB as float64 for 138 players)

TICK_DTYPE = numpy.dtype([
    ("time", "<f8"),
    ("falcon_location", "<f8"),
    ("falcon_wingspan", "<f8"),
    ("dove_location", "<f8"),
    ("falcon_id", "<u2"),
])
STATUS_SUCCESS = 0
STATUS_NONE = 1
STATUS_FAILED = 2

HORIZON_SECONDS = 3.0
RESTART_BACKWARD_SECONDS = 60.0  # a game restart: the time goes back by more (smaller steps back are clock jitter)
LIKELIHOOD_EPSILON = 1e-8
LATE_THRESHOLD_NANOSECONDS = 52_000_000

INVESTMENT_FRACTION = 0.0001
INFLATION_BASIS_POINTS = 1
INITIAL_WEALTH = 1000.0
ALPHA_SHORT = 1 / (20 * 1000 / 60)  # 20 seconds (1,000 ticks are about a minute)
ALPHA_LONG = 1 / (20 * 1000)  # 20 minutes
SHORT_WEIGHT = 0.5
WARM_UP_TICKS = 20 * 1000
PRIZE_FREQUENCY_TICKS = 1000
THRESHOLD_WEALTH = 1700.0  # live since December 2025 (2,000 before): the history caps the wealth at 1,700, prizes of 500
WEALTH_THRESHOLD = 200.0

TOTAL_WEALTH_METRIC_NAME = "total-wealth"
LOG_LIKELIHOOD_METRIC_NAME = "log-likelihood"


class ParticipantVisibleError(Exception):
    """Custom exception for errors related to participant visibility."""
    pass


tracer = Tracer()


def check(
    prediction_directory_path: str,
    data_directory_path: str,
):
    prediction_file = _open_prediction(prediction_directory_path)
    ticks = _load_ticks(data_directory_path)

    with tracer.log("Check the number of answers"):
        answer_count = prediction_file.metadata.num_rows
        if answer_count != len(ticks):
            raise ParticipantVisibleError(f"Expected {len(ticks):,} answers, got {answer_count:,}")

    with tracer.log("Check the statuses"):
        statuses = _read_columns(prediction_file, ["status"])["status"]
        if not numpy.isin(statuses, [STATUS_SUCCESS, STATUS_NONE, STATUS_FAILED]).all():
            raise ParticipantVisibleError("Unknown answer status")


def score(
    prediction_directory_path: str,
    data_directory_path: str,
    target_and_metrics: List[Tuple[Target, List[Metric]]],
):
    _ensure_density_normalization()

    _, metrics = target_and_metrics[0]
    metrics_by_name = {metric.name: metric for metric in metrics}

    prediction_file = _open_prediction(prediction_directory_path)
    ticks = _load_ticks(data_directory_path)
    if prediction_file.metadata.num_rows != len(ticks):
        raise ValueError(f"the prediction has {prediction_file.metadata.num_rows:,} answers, the feed {len(ticks):,} ticks")

    prediction = _read_columns(prediction_file, ["status", "sent_ns", "received_ns"])

    with tracer.log("Resolve each tick"):
        resolving_index = resolve(ticks["time"])
        if not (resolving_index >= 0).any():
            raise ValueError("no tick to score")

    with tracer.log("Compute the likelihoods"):
        likelihoods = likelihoods_of(ticks, resolving_index, prediction["status"], _iterate_densities(prediction_file))

    scores: Dict[int, ScoredMetric] = {}

    # a late answer sits the tick out, as a timeout in the live game
    late = (prediction["received_ns"] - prediction["sent_ns"]) > LATE_THRESHOLD_NANOSECONDS
    participating = likelihoods.copy()
    participating[late] = numpy.nan

    metric = metrics_by_name.get(LOG_LIKELIHOOD_METRIC_NAME)
    if metric is not None:
        answered = participating[~numpy.isnan(participating)]
        resolved_count = int((resolving_index >= 0).sum())
        value = float(numpy.log(answered + LIKELIHOOD_EPSILON).mean()) if len(answered) else float(numpy.log(LIKELIHOOD_EPSILON))
        print(f"log-likelihood: {value:.6f} over the {len(answered):,} answered ticks ({len(answered) / max(resolved_count, 1):.1%} of the {resolved_count:,} resolved)")
        scores[metric.id] = ScoredMetric(value=value)

    metric = metrics_by_name.get(TOTAL_WEALTH_METRIC_NAME)
    if metric is not None:
        field = _load_field(data_directory_path)
        if len(field) != len(ticks):
            raise ValueError(f"the field has {len(field):,} ticks, the feed {len(ticks):,}")

        with tracer.log("Simulate the game"):
            result = replay_wealth(ticks["time"], field, participating)

        value = float(result["total_wealth"] - INITIAL_WEALTH)
        field_gains = result["field_gains"]
        print(f"total wealth: {result['total_wealth']:,.2f} (wealth {result['wealth']:,.2f}, prizes {result['prizes']:,.0f}), paid on {result['paid_ticks']:,} ticks, sat out {result['sat_out_ticks']:,} ({int(late.sum()):,} late)")
        print(f"the 2025 players in the same game: best {field_gains.max():,.2f}, median {numpy.median(field_gains):,.2f}, total {field_gains.sum():,.2f}; rank {int((field_gains > value).sum()) + 1} of {len(field_gains) + 1}")
        scores[metric.id] = ScoredMetric(value=value)

    if not scores:
        raise ValueError(f"no known metric in {list(metrics_by_name)}")

    return scores


def resolve(times: numpy.ndarray) -> numpy.ndarray:
    """
    For each tick, the index of the tick that resolves it: the first one at least `HORIZON_SECONDS` later in the same
    game (the time goes back by more than `RESTART_BACKWARD_SECONDS` when the game restarts), or -1.
    """

    resolving_index = numpy.full(len(times), -1, dtype=numpy.int64)

    restarts = numpy.flatnonzero(numpy.diff(times) < -RESTART_BACKWARD_SECONDS) + 1
    for start, end in zip(numpy.concatenate([[0], restarts]), numpy.concatenate([restarts, [len(times)]])):
        segment = numpy.maximum.accumulate(times[start:end])  # a step back of clock jitter does not break the search
        found = numpy.searchsorted(segment, times[start:end] + HORIZON_SECONDS, side="left")
        inside = found < len(segment)
        resolving_index[start:end][inside] = start + found[inside]

    return resolving_index


def likelihoods_of(
    ticks: numpy.ndarray,
    resolving_index: numpy.ndarray,
    statuses: numpy.ndarray,
    density_batches: Iterable[List[Optional[str]]],
) -> numpy.ndarray:
    """
    The likelihood of each resolved tick's density, NaN when there is none (missing, failed, or not resolved).
    `density_batches` gives the densities in order, a batch at a time: the whole column does not fit in memory.
    """

    dove_locations = ticks["dove_location"]
    scored = (resolving_index >= 0) & (statuses == STATUS_SUCCESS)

    likelihoods = numpy.full(len(ticks), numpy.nan)
    offset = 0
    for densities in density_batches:
        end = offset + len(densities)
        for index in numpy.flatnonzero(scored[offset:end]):
            likelihoods[offset + index] = likelihood_of(densities[index], dove_locations[resolving_index[offset + index]])

        offset = end

    if offset != len(ticks):
        raise ValueError(f"read {offset:,} densities, expected {len(ticks):,}")

    return likelihoods


def prize_of(wealth: float) -> float:
    """The prize withdrawn from a wealth above `THRESHOLD_WEALTH` at a prize tick (500 just above 1,700, as live)."""

    return float(numpy.round((wealth - THRESHOLD_WEALTH) + 0.3 * (THRESHOLD_WEALTH - WEALTH_THRESHOLD), -2))


def replay_wealth(
    times: numpy.ndarray,
    field: numpy.ndarray,
    likelihoods: Optional[numpy.ndarray],
) -> dict:
    """
    The whole game simulated: every 2025 player (`field`: per tick, each one's blended EWMA where it was paid, NaN
    elsewhere) and the player (`likelihoods`: NaN where it sits out; None: the 2025 players alone), each with its own
    wealth, so what the player takes from a pot comes out of the 2025 players' wealth.
    """

    tick_count, field_count = field.shape
    inflation = 1 + INFLATION_BASIS_POINTS / 10000.0

    field_wealth = numpy.full(field_count, INITIAL_WEALTH)
    field_prizes = numpy.zeros(field_count)

    times = times.tolist()
    likelihoods = likelihoods.tolist() if likelihoods is not None else None
    wealth = INITIAL_WEALTH
    prizes = 0.0
    short = long = None
    warm_up_left = WARM_UP_TICKS
    paid_ticks = sat_out_ticks = 0
    previous_time = None

    for chunk_start in range(0, tick_count, FIELD_CHUNK_TICKS):
        chunk_end = min(chunk_start + FIELD_CHUNK_TICKS, tick_count)
        blend = numpy.asarray(field[chunk_start:chunk_end], dtype=numpy.float64)
        paid = ~numpy.isnan(blend)
        weights = numpy.exp(numpy.where(paid, blend, -numpy.inf))
        weight_totals = weights.sum(axis=1)
        participating = paid.any(axis=1)

        for offset in range(chunk_end - chunk_start):
            index = chunk_start + offset
            own_weight = 0.0
            investment = 0.0

            if likelihoods is not None:
                time = times[index]
                if previous_time is not None and time < previous_time - RESTART_BACKWARD_SECONDS:  # a game restart: the EWMAs warm up again
                    short = long = None
                    warm_up_left = WARM_UP_TICKS
                previous_time = time

                likelihood = likelihoods[index]
                if likelihood != likelihood:  # NaN: sits out
                    sat_out_ticks += 1
                else:
                    log_likelihood = math.log(likelihood + LIKELIHOOD_EPSILON)
                    if long is None:
                        short = long = log_likelihood
                    else:
                        short = ALPHA_SHORT * log_likelihood + (1 - ALPHA_SHORT) * short
                        long = ALPHA_LONG * log_likelihood + (1 - ALPHA_LONG) * long

                    if warm_up_left <= 0 and participating[offset]:
                        own_weight = math.exp(SHORT_WEIGHT * short + (1 - SHORT_WEIGHT) * long)
                        investment = INVESTMENT_FRACTION * wealth

                if warm_up_left > 0:
                    warm_up_left -= 1

            if participating[offset]:
                paid_here = paid[offset]
                pot_value = (INVESTMENT_FRACTION * float(field_wealth @ paid_here) + investment) * inflation
                denominator = weight_totals[offset] + own_weight
                field_wealth += pot_value * weights[offset] / denominator - INVESTMENT_FRACTION * field_wealth * paid_here
                if own_weight > 0.0:
                    wealth += pot_value * own_weight / denominator - investment
                    paid_ticks += 1

            if (index + 1) % PRIZE_FREQUENCY_TICKS == 0:
                over = field_wealth > THRESHOLD_WEALTH
                if over.any():
                    field_prize = numpy.round((field_wealth[over] - THRESHOLD_WEALTH) + 0.3 * (THRESHOLD_WEALTH - WEALTH_THRESHOLD), -2)
                    field_wealth[over] -= field_prize
                    field_prizes[over] += field_prize
                if wealth > THRESHOLD_WEALTH:
                    prize = prize_of(wealth)
                    wealth -= prize
                    prizes += prize

    field_gains = field_wealth + field_prizes - INITIAL_WEALTH
    return {
        "total_wealth": wealth + prizes,
        "wealth": wealth,
        "prizes": prizes,
        "paid_ticks": paid_ticks,
        "sat_out_ticks": sat_out_ticks,
        "field_gains": field_gains,
    }


def likelihood_of(density_json: str, target: float) -> float:
    """As the live game: `density_pdf`, or the legacy gaussian; 0 when invalid or not finite."""

    from densitypdf import density_pdf

    try:
        density = json.loads(density_json)
        if not isinstance(density, dict):
            return 0.0

        try:
            value = density_pdf(density_dict=density, x=target)
        except Exception:
            value = _legacy_density_pdf(density, target)

        value = float(value)
    except Exception:
        return 0.0

    return value if math.isfinite(value) and value > 0 else 0.0


def _legacy_density_pdf(density: dict, target: float) -> float:
    if density.get("model_type") != "gaussian":
        raise ValueError("unsupported density")

    from scipy.stats import norm

    mu = density["model_params"]["mu"]
    sigma = max(0.001, density["model_params"]["sigma"])
    return norm.pdf(target, loc=mu, scale=max(sigma, 1e-8))


def _ensure_density_normalization():
    """densitypdf < 0.1.4 does not normalize the mixture weights: weights summing over 1 would inflate the score."""

    installed = tuple(int(part) for part in version("densitypdf").split(".")[:3])
    if installed < (0, 1, 4):
        raise RuntimeError(f"densitypdf >= 0.1.4 is required, {version('densitypdf')} is installed")


def _open_prediction(
    prediction_directory_path: str,
) -> pyarrow.parquet.ParquetFile:
    path = os.path.join(prediction_directory_path, PREDICTION_FILE_NAME)
    if not os.path.exists(path):
        raise ParticipantVisibleError(f"No {PREDICTION_FILE_NAME} found")

    return pyarrow.parquet.ParquetFile(path)


def _read_columns(
    prediction_file: pyarrow.parquet.ParquetFile,
    column_names: List[str],
) -> Dict[str, numpy.ndarray]:
    """Small columns only (numbers): never the densities, which are read in batches."""

    with tracer.log(f"Load the prediction's {', '.join(column_names)}"):
        table = prediction_file.read(columns=column_names)
        return {name: table.column(name).to_numpy() for name in column_names}


def _iterate_densities(
    prediction_file: pyarrow.parquet.ParquetFile,
) -> Iterator[List[Optional[str]]]:
    for batch in prediction_file.iter_batches(batch_size=DENSITY_BATCH_SIZE, columns=["density"]):
        yield batch.column(0).to_pylist()


def _load_ticks(
    data_directory_path: str,
) -> numpy.ndarray:
    with tracer.log("Load the ticks"):
        return numpy.fromfile(os.path.join(data_directory_path, TICKS_FILE_NAME), dtype=TICK_DTYPE)


def _load_field(
    data_directory_path: str,
) -> numpy.ndarray:
    """The 2025 players' blended EWMAs per tick (ticks x players, float16, NaN where not paid), memory mapped."""

    with tracer.log("Load the field"):
        return numpy.load(os.path.join(data_directory_path, FIELD_FILE_NAME), mmap_mode="r")
