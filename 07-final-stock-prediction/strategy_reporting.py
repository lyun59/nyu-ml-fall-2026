"""Paired S001 evidence from supplied evaluator outputs, with no file reads.

The four development folds start from cash separately. Pooled Sharpe describes
their concatenated net returns, not a continuously funded portfolio. All
development confidence intervals are exploratory; resampling preserves folds
and original calendar-row gaps and recomputes both Sharpes on paired draws.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from volatility_strategy import annualized_sharpe, _assert_public_agreement


BLOCK_LENGTH = 20
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 0
MIN_SHARPE_IMPROVEMENT = 0.10
MIN_POSITIVE_FOLDS = 3
IDENTITY_COLUMNS = ["fold", "row_id", "target_date"]


def _make_indices(identity, repetitions=BOOTSTRAP_REPETITIONS):
    """Same fixed-size, contiguous-segment rule used in the development study.

    Segments shorter than 20 rows are retained whole and counted explicitly;
    the resulting limitation is reported rather than bridging missing rows.
    """
    fold = identity.fold.to_numpy()
    row_id = identity.row_id.to_numpy(dtype=int)
    breaks = np.r_[0, np.flatnonzero((fold[1:] != fold[:-1]) | (np.diff(row_id) != 1)) + 1, len(identity)]
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    samples, short_segments = [], 0
    for start, stop in zip(breaks[:-1], breaks[1:]):
        size = int(stop - start)
        if size < BLOCK_LENGTH:
            samples.append(np.tile(np.arange(start, stop), (repetitions, 1)))
            short_segments += 1
        else:
            n_blocks = (size + BLOCK_LENGTH - 1) // BLOCK_LENGTH
            starts = generator.integers(0, size - BLOCK_LENGTH + 1, size=(repetitions, n_blocks))
            indices = (starts[:, :, None] + np.arange(BLOCK_LENGTH)).reshape(repetitions, -1)[:, :size]
            samples.append(indices + start)
    return np.concatenate(samples, axis=1), dict(short_segments=short_segments, n_segments=len(samples))


def _sample_sharpes(values):
    means = values.mean(axis=1)
    deviations = values.std(axis=1, ddof=1)
    result = np.zeros(len(values), dtype=float)
    np.divide(means * np.sqrt(252), deviations, out=result, where=deviations > 0)
    return result


def paired_sharpe_interval(candidate_net, baseline_net, *, row_ids, fold_ids=None,
                           repetitions=BOOTSTRAP_REPETITIONS, ci_scope="exploratory"):
    """Compare aligned net-return Series, preserving their original row IDs.

    row_ids refer to the unscreened price calendar within each fold; local row
    numbers are sufficient because draws never cross folds. A filtered date
    must leave its original hole. For a final single-period evaluation, omit
    fold_ids and supply an explicit final-test ci_scope; this function itself
    does not open data, choose a strategy or perform an evaluation backtest.
    """
    if not isinstance(candidate_net, pd.Series) or not isinstance(baseline_net, pd.Series):
        raise TypeError("Paired net returns must be date-indexed pandas Series")
    dates = pd.DatetimeIndex(pd.to_datetime(candidate_net.index, errors="raise"))
    peer_dates = pd.DatetimeIndex(pd.to_datetime(baseline_net.index, errors="raise"))
    if (len(dates) < 2 or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or not dates.equals(peer_dates)):
        raise ValueError("Paired dates must be identical, chronological, unique and contain at least two rows")
    candidate = candidate_net.to_numpy(dtype=float)
    baseline = baseline_net.to_numpy(dtype=float)
    if not np.isfinite(candidate).all() or not np.isfinite(baseline).all():
        raise ValueError("Paired net returns must be finite")
    row_ids = np.asarray(row_ids)
    folds = np.ones(len(dates), dtype=int) if fold_ids is None else np.asarray(fold_ids)
    if (row_ids.shape != (len(dates),) or folds.shape != (len(dates),)
            or not np.isfinite(row_ids).all() or not np.isfinite(folds).all()
            or not np.equal(row_ids, row_ids.astype(int)).all()
            or not np.equal(folds, folds.astype(int)).all() or (row_ids < 0).any()):
        raise ValueError("Original row IDs and fold IDs must be aligned finite integers")
    identity = pd.DataFrame(dict(fold=folds.astype(int), row_id=row_ids.astype(int), target_date=dates))
    for _, group in identity.groupby("fold", sort=False):
        if not group.row_id.is_unique or not group.row_id.is_monotonic_increasing:
            raise ValueError("Original row IDs must increase within each fold")
    if not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError("Bootstrap repetitions must be a positive integer")
    indices, info = _make_indices(identity, repetitions=int(repetitions))
    differences = _sample_sharpes(candidate[indices]) - _sample_sharpes(baseline[indices])
    if not np.isfinite(differences).all():
        raise FloatingPointError("Non-finite resampled Sharpe difference")
    low, high = np.percentile(differences, [2.5, 97.5])
    model, benchmark = annualized_sharpe(candidate), annualized_sharpe(baseline)
    manifest = dict(
        index_key=hashlib.sha256(pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()).hexdigest(),
        indices_hash=hashlib.sha256(indices.tobytes()).hexdigest(), n=len(identity),
        repetitions=int(repetitions), block_length=BLOCK_LENGTH, seed=BOOTSTRAP_SEED,
        pairing="identical sampled rows for strategy and costed buy-and-hold",
        difference="Sharpe_strategy minus Sharpe_costed_buy_hold", ci_scope=ci_scope,
        **info,
    )
    return dict(model=model, baseline=benchmark, difference=model - benchmark,
                n=len(identity), higher_is_better=True, ci_low=float(low), ci_high=float(high),
                ci_scope=ci_scope, units="annualized Sharpe difference", bootstrap_manifest=manifest)


def _fold_daily(fold, result):
    candidate, baseline = result["daily"].copy(), result["baseline_daily"].copy()
    if not candidate.index.equals(baseline.index):
        raise ValueError("Supplied strategy and baseline dates differ")
    if (candidate.empty or candidate.index.hasnans or not candidate.index.is_unique
            or not candidate.index.is_monotonic_increasing
            or pd.DatetimeIndex(candidate.index).max() >= pd.Timestamp("2024-01-01")):
        raise ValueError("Development fold dates must be valid, ordered and pre-2024")
    required = {"net_return", "held", "turnover", "equity"}
    if not required.issubset(candidate) or not required.issubset(baseline):
        raise ValueError("Supplied evaluator daily evidence is incomplete")
    for summary, daily in [(result["summary"], candidate), (result["baseline_summary"], baseline)]:
        _assert_public_agreement(summary, dict(daily=daily, clipped_days=summary["clipped_days"],
                                              ruin_date=summary["ruin_date"]))
        if int(summary["n_trades"]) != sum(int(value) for value in summary["trades_by_year"].values()):
            raise ValueError("Completed-trade totals disagree with the given trades_by_year field")
    if "row_id" in candidate:
        row_ids = candidate.row_id.to_numpy()
        if "row_id" in baseline and not np.array_equal(row_ids, baseline.row_id.to_numpy()):
            raise ValueError("Paired original row IDs differ")
    else:
        calendar = pd.DatetimeIndex(pd.to_datetime(result["prices"]["AAPL"].Dt, errors="raise"))
        if calendar.hasnans or not calendar.is_unique or not calendar.is_monotonic_increasing:
            raise ValueError("Supplied unscreened price calendar must be valid and chronological")
        row_ids = calendar.get_indexer(pd.DatetimeIndex(candidate.index))
        if (row_ids < 0).any():
            raise ValueError("Every target date must occur in the supplied price calendar")
    frame = pd.DataFrame(dict(fold=int(fold), row_id=row_ids, target_date=pd.DatetimeIndex(candidate.index),
                              model_net=candidate.net_return.to_numpy(), baseline_net=baseline.net_return.to_numpy(),
                              model_held=candidate.held.to_numpy(), baseline_held=baseline.held.to_numpy(),
                              model_turnover=candidate.turnover.to_numpy(), baseline_turnover=baseline.turnover.to_numpy()))
    return frame


def _trades_json(summary):
    return json.dumps({str(key): int(value) for key, value in summary["trades_by_year"].items()}, sort_keys=True)


def _criteria(comparisons):
    pooled = comparisons.loc[comparisons.fold.eq("pooled")].iloc[0]
    folds = comparisons.loc[~comparisons.fold.eq("pooled")]
    if len(folds) != 4:
        raise ValueError("The approved S001 criterion requires exactly four development folds")
    positive = int(folds.sharpe_difference.gt(0).sum())
    magnitude = bool(pooled.sharpe_difference >= MIN_SHARPE_IMPROVEMENT)
    interval = bool(pooled.ci_low > 0)
    stability = positive >= MIN_POSITIVE_FOLDS
    values = [
        ("pooled_sharpe_improvement", magnitude, float(pooled.sharpe_difference), "Pooled Sharpe difference >= 0.10"),
        ("pooled_ci_positive", interval, float(pooled.ci_low), "Exploratory paired CI lower bound > 0"),
        ("positive_folds", stability, positive, "Positive Sharpe difference in at least 3 of 4 folds"),
        ("overall", magnitude and interval and stability,
         f"delta={pooled.sharpe_difference:.12g}; CI low={pooled.ci_low:.12g}; positive folds={positive}/4",
         "All three predeclared conditions must hold"),
    ]
    return pd.DataFrame([dict(hypothesis="S001", criterion=name, criterion_met=met,
                              observed=observed, threshold=threshold, ci_scope="exploratory")
                         for name, met, observed, threshold in values])


def evaluate_strategy_folds(fold_results, *, repetitions=BOOTSTRAP_REPETITIONS):
    """Report supplied results for the four approved, independent-start folds.

    Returns comparisons, daily_returns, bootstrap_manifest and criteria tables.
    Each per-fold return/drawdown comes from the unchanged public evaluator;
    pooled return/drawdown are deliberately absent because the folds reset.
    """
    if not isinstance(fold_results, dict) or set(fold_results) != {1, 2, 3, 4}:
        raise ValueError("Supply exactly the four numbered development-fold evaluator outputs")
    daily = pd.concat([_fold_daily(fold, fold_results[fold]) for fold in range(1, 5)], ignore_index=True)
    if not daily.target_date.is_unique or not daily.target_date.is_monotonic_increasing:
        raise ValueError("Development folds must be chronological and nonoverlapping")
    comparisons, manifests = [], []
    slices = [(fold, daily.loc[daily.fold.eq(fold)]) for fold in range(1, 5)] + [("pooled", daily)]
    for fold, rows in slices:
        result = paired_sharpe_interval(
            pd.Series(rows.model_net.to_numpy(), index=pd.DatetimeIndex(rows.target_date)),
            pd.Series(rows.baseline_net.to_numpy(), index=pd.DatetimeIndex(rows.target_date)),
            row_ids=rows.row_id.to_numpy(), fold_ids=rows.fold.to_numpy(), repetitions=repetitions,
        )
        row = dict(fold=fold, n=result["n"], model_sharpe=result["model"], baseline_sharpe=result["baseline"],
                   sharpe_difference=result["difference"], ci_low=result["ci_low"], ci_high=result["ci_high"],
                   model_realized_vol_annual=float(rows.model_net.std(ddof=1) * np.sqrt(252)),
                   baseline_realized_vol_annual=float(rows.baseline_net.std(ddof=1) * np.sqrt(252)),
                   model_mean_exposure=float(rows.model_held.mean()), baseline_mean_exposure=float(rows.baseline_held.mean()),
                   ci_scope="exploratory", units="annualized Sharpe difference",
                   pooled_convention="concatenated independently cash-started folds; not a continuously funded portfolio",
                   short_segments=result["bootstrap_manifest"]["short_segments"],
                   n_segments=result["bootstrap_manifest"]["n_segments"])
        if fold != "pooled":
            for prefix, summary in [("model", fold_results[fold]["summary"]),
                                    ("baseline", fold_results[fold]["baseline_summary"])]:
                for field in ("cumulative_return", "max_drawdown", "turnover_per_year", "time_in_market", "ruin_date"):
                    row[f"{prefix}_{field}"] = summary[field]
                row[f"{prefix}_completed_trades"] = int(summary["n_trades"])
                row[f"{prefix}_trades_by_year"] = _trades_json(summary)
                row[f"{prefix}_clipped_days"] = int(summary["clipped_days"])
        else:
            for prefix in ["model", "baseline"]:
                summary_key = "summary" if prefix == "model" else "baseline_summary"
                summary_values = [fold_results[key][summary_key] for key in range(1, 5)]
                trades = {}
                for summary in summary_values:
                    for year, value in summary["trades_by_year"].items():
                        trades[str(year)] = trades.get(str(year), 0) + int(value)
                row.update({f"{prefix}_cumulative_return": np.nan, f"{prefix}_max_drawdown": np.nan,
                            f"{prefix}_turnover_per_year": float(rows[f"{prefix}_turnover"].sum() / (len(rows) / 252)),
                            f"{prefix}_time_in_market": float(rows[f"{prefix}_held"].abs().gt(0).mean()),
                            f"{prefix}_completed_trades": sum(int(value["n_trades"]) for value in summary_values),
                            f"{prefix}_trades_by_year": json.dumps(trades, sort_keys=True),
                            f"{prefix}_clipped_days": sum(int(value["clipped_days"]) for value in summary_values),
                            f"{prefix}_ruin_date": None})
        comparisons.append(row)
        manifests.append(dict(fold=fold, **result["bootstrap_manifest"]))
    comparisons = pd.DataFrame(comparisons)
    return dict(comparisons=comparisons, daily_returns=daily,
                bootstrap_manifest=pd.DataFrame(manifests), criteria=_criteria(comparisons))
