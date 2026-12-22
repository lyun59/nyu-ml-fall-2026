"""Fresh development experiments from the training frames supplied by Setup.

The code uses the same chronological splits and model families as the original
study. Each run estimates its own baselines and learns all model parameters.
"""

import numpy as np
import pandas as pd

from final_model import EFFECTIVE_LOOKBACK
from ridge_pipeline import prepare_ridge_data
from ridge_diagnostics import run_ridge_diagnostics
from ridge_addons import analyze_tail_sensitivity, analyze_mean_reference, audit_prediction_spread
from gru_pipeline import prepare_gru_data, run_gru_experiment
from gru_reporting import evaluate_gru
from lstm_pipeline import prepare_lstm_data, run_lstm_experiment
from lstm_reporting import evaluate_lstm
from cnn_pipeline import prepare_cnn_data, run_cnn_experiment
from cnn_reporting import evaluate_cnn
import cross_asset_pipeline as cross


def development_folds(train):
    """Choose the four expanding folds by trading-row position, with two gaps."""
    cal = pd.DatetimeIndex(train["AAPL"]["Dt"])
    if cal.hasnans or not cal.is_unique or not cal.is_monotonic_increasing:
        raise ValueError("AAPL training dates must be unique and ordered")
    if cal[-1] >= pd.Timestamp("2024-01-01"):
        raise ValueError("The training argument includes test dates")
    gap = EFFECTIVE_LOOKBACK
    stop = len(cal) - gap
    rows = []
    for fold, year in enumerate((2016, 2018, 2020, 2022), 1):
        start = cal.searchsorted(pd.Timestamp(year, 1, 1))
        end = min(stop, cal.searchsorted(pd.Timestamp(year + 2, 1, 1)))
        fitting, validation = cal[gap:start-gap], cal[start:end]
        assert fitting[-1] < validation[0] <= validation[-1] < cal[stop]
        rows.append(dict(fold=fold, train_start=fitting[0], train_end=fitting[-1],
                         n_train=len(fitting), validation_start=validation[0],
                         validation_end=validation[-1], n_validation=len(validation)))
    return pd.DataFrame(rows)


def _history(train, end, tickers=("AAPL",)):
    return {t: train[t].loc[train[t].Dt.le(end)].reset_index(drop=True) for t in tickers}


def run_ridge(train):
    """Fit P1, freeze each fold's signed mean and identify the common tail dates."""
    folds = development_folds(train)
    data = prepare_ridge_data(_history(train, folds.validation_end.max()))
    result = run_ridge_diagnostics(data, folds)
    means = []
    for f in folds.itertuples(index=False):
        fitting = data["dates"].target_date.between(f.train_start, f.train_end)
        signed = data["targets"].loc[fitting, "simple_return"].dropna()
        assert len(signed) == f.n_train
        means.append(dict(fold=f.fold, train_start=f.train_start, train_end=f.train_end,
                          target="simple_return", n_train=len(signed), constant=signed.mean()))
    result["means"] = pd.DataFrame(means)
    result["folds"] = folds
    pred = result["predictions"]
    result["tail"] = analyze_tail_sensitivity(pred, result["baseline_records"])
    result["mean"] = analyze_mean_reference(pred, result["means"])
    result["spread"] = audit_prediction_spread(pred, result["selections"], result["coefficients"])
    return result


def _error_tables(result, dropped_dates):
    """Attribute the full ensemble's excess squared loss over the fitting mean."""
    daily = result["evaluation"]["comparison_losses"]
    daily = daily.loc[daily.comparison.eq("full_mean")].copy()
    daily["excess"] = daily.loss_candidate - daily.loss_baseline
    daily["subset"] = np.where(daily.target_date.isin(dropped_dates.target_date),
                               "excluded extremes", "retained")
    errors = daily.groupby("fold", as_index=False).agg(
        n=("excess", "size"), cumulative_excess_squared_loss=("excess", "sum"),
        mean_excess_squared_loss=("excess", "mean"),
        baseline_mse=("loss_baseline", "mean"), model_mse=("loss_candidate", "mean"))
    total = errors.cumulative_excess_squared_loss.sum()
    errors["share_of_net_excess_percent"] = (
        100 * errors.cumulative_excess_squared_loss / total if total else np.nan)
    result["errors"] = errors.merge(result["selections"][["fold", "selected_epoch"]],
                                    on="fold", validate="one_to_one")
    totals = daily.groupby("subset", as_index=False).agg(
        n=("excess", "size"), cumulative_excess_squared_loss=("excess", "sum"),
        baseline_mse=("loss_baseline", "mean"), model_mse=("loss_candidate", "mean"))
    totals["G_percent"] = 100 * (1 - totals.model_mse / totals.baseline_mse)
    result["tail_contributions"] = totals
    result["worst_dates"] = daily.nlargest(5, "excess")[
        ["fold", "target_date", "y", "pred", "baseline_pred", "excess"]].reset_index(drop=True)


def run_network(name, train, ridge, previous=None):
    """Train both variants and all three seeds, then evaluate their seed means."""
    methods = {
        "GRU": (prepare_gru_data, run_gru_experiment, evaluate_gru, ()),
        "LSTM": (prepare_lstm_data, run_lstm_experiment, evaluate_lstm, ("GRU",)),
        "CNN": (prepare_cnn_data, run_cnn_experiment, evaluate_cnn, ("GRU", "LSTM")),
    }
    prepare, fit, evaluate, peers = methods[name.upper()]
    prior = {k.upper(): v for k, v in (previous or {}).items()}
    matched = [prior[k]["ensemble_predictions"] for k in peers]
    data = prepare(_history(train, ridge["folds"].validation_end.max()))
    result = fit(data, ridge["fits"])
    dropped = ridge["tail"]["dropped_dates"]
    args = (result["ensemble_predictions"], ridge["predictions"], ridge["means"], *matched)
    result["evaluation"] = evaluate(*args)
    result["tail"] = evaluate(*args, dropped_dates=dropped)
    result["seed_mse"] = result["predictions"].groupby(
        ["fold", "variant", "seed"], as_index=False).agg(mse=("loss", "mean"))
    _error_tables(result, dropped)
    return result


def run_cross(train, ridge):
    """Fit the three post-test O1 arms from the same development history."""
    end = ridge["folds"].validation_end.max()
    frames = _history(train, end, ("AAPL", "SPY", "XLK"))
    data = cross.prepare_data(frames)
    result = cross.fit_experiment(data, ridge["fits"])
    ensemble = result["ensemble_predictions"]
    predictions = result["predictions"]
    assert len(result["fits"]) == cross.planned_fit_count()
    assert result["fits"].status.eq("complete").all()
    result["coverage"] = data["coverage"]
    for prefix, dates in (("", None), ("tail_", ridge["tail"]["dropped_dates"])):
        report = cross.evaluate(ensemble, ridge["predictions"], ridge["means"], tail=dates)
        for key, table in report.items():
            result[prefix + key] = table
        result[prefix + "criteria"] = cross.criteria(report["comparisons"])
    result["seed_mse"] = predictions.groupby(
        ["fold", "arm", "seed"], as_index=False).agg(mse=("loss", "mean"))
    return result
