"""S001 volatility-targeting strategy and its independent final-test entrypoint.

Importing this module never opens market data. ``metric_test()`` is deliberately
an explicit final-test operation: it reads AAPL's given 2024 sample, evaluates
only the frozen S001 rule, and does not fit or choose any setting. Development
uses supplied histories through volatility_strategy.evaluate_fold instead.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import volatility_strategy as strategy


REQUIRED_COLUMNS = ("Dt", "Close", "Factor", "Div")
TRAIN_CHUNK_ROWS = 1024


def compute_positions(history):
    """Expose the approved causal rule with the teacher's close-dated weights."""
    return strategy.compute_positions(history)


def _check_dates(frame, *, name, previous=None, lower=None, upper=None):
    dates = pd.to_datetime(frame["Dt"], errors="raise")
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError(f"{name} dates must be valid, sorted and unique")
    if previous is not None and len(dates) and not dates.iloc[0] > previous:
        raise ValueError(f"{name} dates overlap or are not chronological")
    if lower is not None and dates.lt(lower).any():
        raise ValueError(f"{name} contains dates before its permitted period")
    if upper is not None and dates.ge(upper).any():
        raise ValueError(f"{name} contains dates after its permitted period")
    return frame.assign(Dt=dates)


def _load_final_history(base):
    """Stream four training columns, retaining only the required 21-row tail.

    This is called only by the explicit final-test function. Streaming avoids
    retaining the full training period in memory and validates its chronology;
    no non-AAPL file or unused market column is loaded into a DataFrame.
    """
    base = Path(base)
    tail = None
    previous = None
    train_path = base / "Data" / "train" / "AAPL.csv"
    with pd.read_csv(train_path, usecols=list(REQUIRED_COLUMNS), chunksize=TRAIN_CHUNK_ROWS) as chunks:
        for chunk in chunks:
            checked = _check_dates(chunk, name="Training", previous=previous,
                                   upper=pd.Timestamp("2024-01-01"))
            if checked.empty:
                continue
            previous = checked.Dt.iloc[-1]
            tail = checked.tail(strategy.RAW_LOOKBACK).copy() if tail is None else pd.concat(
                [tail, checked], ignore_index=True).tail(strategy.RAW_LOOKBACK).copy()
    if tail is None or len(tail) < strategy.RAW_LOOKBACK:
        raise ValueError("The final strategy check requires 21 pre-test AAPL rows")
    sample = pd.read_csv(base / "Data" / "sample" / "AAPL.csv", usecols=list(REQUIRED_COLUMNS))
    sample = _check_dates(sample, name="Sample", previous=previous,
                          lower=pd.Timestamp("2024-01-01"), upper=pd.Timestamp("2025-01-01"))
    if sample.empty:
        raise ValueError("The 2024 AAPL sample has no target rows")
    combined = pd.concat([tail, sample], ignore_index=True)
    return combined, tail.Dt.iloc[-1], pd.DatetimeIndex(sample.Dt, name="Dt")


def metric_test():
    """Evaluate frozen S001 versus costed AAPL buy-and-hold on 2024, once.

    Run from the folder containing Data/. Every sample target is included,
    with the preceding close and volatility context supplied from training.
    Both sides use the given evaluator's lag, five-basis-point costs, cash and
    ruin conventions. The paired interval resamples their aligned net returns
    in 20-row blocks and recomputes candidate-minus-baseline annualized Sharpe.
    This function performs no fitting, writes no files and changes no rule.
    """
    from strategy_reporting import paired_sharpe_interval

    history, decision_start, expected_dates = _load_final_history(Path.cwd())
    result = strategy.evaluate_fold({"AAPL": history}, decision_start, expected_dates[-1],
                                    verbose=False, seed=0)
    daily, baseline_daily = result["daily"], result["baseline_daily"]
    if (not daily.index.equals(expected_dates) or not baseline_daily.index.equals(expected_dates)
            or result["n"] != len(expected_dates)):
        raise AssertionError("The first or another test target is missing from the paired evaluation")
    calendar = pd.DatetimeIndex(result["prices"]["AAPL"].Dt)
    row_ids = calendar.get_indexer(daily.index)
    if (row_ids < 0).any() or not np.array_equal(row_ids, np.arange(1, len(expected_dates) + 1)):
        raise AssertionError("Original target-row identities must include every 2024 sample date")
    interval = paired_sharpe_interval(daily.net_return, baseline_daily.net_return,
        row_ids=row_ids, repetitions=1000, ci_scope="final test; frozen strategy")
    if (int(interval["n"]) != result["n"]
            or not np.isclose(float(interval["model"]), result["model"], rtol=1e-12, atol=1e-14)
            or not np.isclose(float(interval["baseline"]), result["baseline"], rtol=1e-12, atol=1e-14)):
        raise AssertionError("The paired interval's point scores differ from the given evaluator")
    scores = dict(model=float(interval["model"]), baseline=float(interval["baseline"]),
                  n=int(interval["n"]), higher_is_better=True,
                  ci_low=float(interval["ci_low"]), ci_high=float(interval["ci_high"]))
    if not np.isfinite([scores[key] for key in ("model", "baseline", "ci_low", "ci_high")]).all():
        raise FloatingPointError("The final strategy scores and interval must be finite")
    return scores
