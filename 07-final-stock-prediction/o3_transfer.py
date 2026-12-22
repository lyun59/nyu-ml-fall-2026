"""O3: unchanged S001 on four development assets, added after the final test.

This module never fits a model, chooses a rule, or accesses Data/sample.
The AAPL key below is explicitly a schema alias for an unchanged single-asset
implementation; each reported result retains the actual ticker separately.
"""
import hashlib

import numpy as np
import pandas as pd

import strategy_reporting as reporting
import volatility_strategy as strategy

TICKERS = ("SPY", "XLK", "MSFT", "GOOG")
LABEL = "added after the single 2024 test; development-only exploration"
REQUIRED_COLUMNS = ("Dt", "Close", "Factor", "Div")
EXPOSURE_CHANGE_TOLERANCE = 1e-12
EXPECTED_FOLDS = (
    (1, "2016-01-04", "2017-12-29", 503),
    (2, "2018-01-02", "2019-12-31", 503),
    (3, "2020-01-02", "2021-12-31", 505),
    (4, "2022-01-03", "2023-09-06", 421),
)


def evaluate_ticker_fold(frame, ticker, decision_start, target_end, *, verbose=True):
    """Call the frozen rule via AAPL schema alias without altering its globals."""
    if ticker not in TICKERS:
        raise ValueError("Unapproved ticker")
    end = pd.Timestamp(target_end)
    if end >= pd.Timestamp("2024-01-01") or frame.Dt.max() >= pd.Timestamp("2024-01-01"):
        raise ValueError("O3 is development-only")
    start = pd.Timestamp(decision_start)
    if len(frame.loc[frame.Dt <= start]) < strategy.RAW_LOOKBACK:
        raise ValueError("Need 21 raw context rows through the decision close")
    prefix = frame.loc[frame.Dt <= end].copy(deep=True)
    if verbose:
        print(f"O3 actual ticker={ticker}; frozen S001 uses the AAPL schema alias; {LABEL}")
    result = strategy.evaluate_fold({"AAPL": prefix}, start, end, verbose=verbose, seed=0)
    result["actual_ticker"] = ticker
    result["scope_label"] = LABEL
    return result


def summarize_transfer(all_results):
    """Use identical dated draws across all assets, preserving every fold/gap."""
    if set(all_results) != set(TICKERS):
        raise ValueError("Supply exactly the four approved assets")
    reports = {ticker: reporting.evaluate_strategy_folds(all_results[ticker]) for ticker in TICKERS}
    reference = reports[TICKERS[0]]
    identity = reference["daily_returns"].loc[:, reporting.IDENTITY_COLUMNS]
    shared = reference["bootstrap_manifest"].copy()
    for ticker in TICKERS:
        current = reports[ticker]
        if not current["daily_returns"].loc[:, reporting.IDENTITY_COLUMNS].equals(identity):
            raise ValueError("All tickers must have exactly the same fold/date/row identity")
        for field in ("fold", "index_key", "indices_hash", "n", "repetitions", "block_length", "seed"):
            if not current["bootstrap_manifest"][field].equals(shared[field]):
                raise AssertionError("Bootstrap draws differ across tickers")
    # Identical deterministic identities/seeds are an explicit common-draw construction,
    # not independent cross-asset draws. Verify each hash from one shared index array.
    for row in shared.itertuples(index=False):
        selected = identity if row.fold == "pooled" else identity.loc[identity.fold.eq(row.fold)]
        indices, _ = reporting._make_indices(selected, repetitions=1000)
        if hashlib.sha256(indices.tobytes()).hexdigest() != row.indices_hash:
            raise AssertionError("Shared bootstrap index reconstruction failed")
    tables, daily, criteria = [], [], []
    for ticker in TICKERS:
        report = reports[ticker]
        table = report["comparisons"].copy()
        changes, entries = {}, {}
        for fold in range(1, 5):
            held = all_results[ticker][fold]["daily"].held
            changes[fold] = int(held.diff().abs().iloc[1:].gt(EXPOSURE_CHANGE_TOLERANCE).sum())
            entries[fold] = int(abs(float(held.iloc[0])) > EXPOSURE_CHANGE_TOLERANCE)
        changes["pooled"], entries["pooled"] = sum(changes.values()), sum(entries.values())
        table["exposure_changes"] = table.fold.map(changes)
        table["initial_entries"] = table.fold.map(entries)
        for frame in (table, report["daily_returns"], report["criteria"]):
            frame.insert(0, "ticker", ticker)
            frame["scope_label"] = LABEL
        tables.append(table)
        daily.append(report["daily_returns"])
        criteria.append(report["criteria"])
    criterion_table = pd.concat(criteria, ignore_index=True)
    overall = criterion_table.loc[criterion_table.criterion.eq("overall")]
    count = int(overall.criterion_met.sum())
    result = dict(
        comparisons=pd.concat(tables, ignore_index=True),
        daily_returns=pd.concat(daily, ignore_index=True),
        criteria=criterion_table,
        shared_bootstrap_manifest=shared.assign(
            tickers=",".join(TICKERS), pairing="same date blocks for all four tickers and both arms",
            scope_label=LABEL),
        primary_criterion=dict(name="O3_C", tickers_meeting_original_S001_criteria=count,
                               tickers_required=3, criterion_met=bool(count >= 3),
                               scope_label=LABEL, intervals="exploratory marginal 95%; not simultaneous"),
    )
    return result
