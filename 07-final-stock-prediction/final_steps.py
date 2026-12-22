"""Rebuild the original final fit and strategy comparisons from supplied price frames.

Each entry point uses the data loaded by the notebook. The two parameter files
are outputs of refit(). They can be deleted before starting a fresh run.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch

import evaluate_strategy as given
import final_evaluation
import final_model
import final_refit
import frozen_lstm
from lstm_model import LSTMReturnModel
import o3_transfer
import strategy_reporting
import volatility_strategy


def _here():
    """Prevent accidental use of a stale import from a different project copy."""
    root = Path.cwd().resolve()
    modules = [final_model, frozen_lstm, final_refit, final_evaluation]
    if Path(__file__).resolve().parent != root or any(
            Path(mod.__file__).resolve().parent != root for mod in modules):
        raise RuntimeError("Run the notebook in its own extracted folder and restart the kernel.")
    return root


def _development(train, ticker):
    frame = train[ticker]
    end = pd.Timestamp(final_refit.TARGET_END)
    raw = frame.loc[frame.Dt.le(end)].copy().reset_index(drop=True)
    assert raw.Dt.is_monotonic_increasing and raw.Dt.is_unique and raw.Dt.iloc[-1] == end
    return raw


def refit(train, epochs, alpha):
    """Train FR001 from scratch, write the two runtime files and verify the reload.

    The registered final configuration is fixed. Also expose the epoch and
    penalty selected by the current development run so numerical differences
    between environments can be seen without changing the original test recipe.
    """
    root = _here()
    raw = _development(train, "AAPL")
    assert len(train["AAPL"]) - len(raw) == final_refit.CONFIG["final_gap_rows"]
    prepared = final_refit.prepare_final_refit_data({"AAPL": raw})
    # The original refitter journals a run in a new, empty folder. All model
    # state we export comes directly from the current function's return value.
    with TemporaryDirectory(prefix="refit-") as work:
        run = final_refit.run_final_refit(prepared, out_dir=work)

    seeds = run["metadata"]["seeds"]
    models = []
    for seed in seeds:
        model = LSTMReturnModel()
        model.load_state_dict(run["state_dicts"][f"FR001_LSTM_S{seed}"], strict=True)
        models.append(model.cpu().eval())
    checkpoint = root / frozen_lstm.FINAL_CHECKPOINT_FILENAME
    baselines = root / frozen_lstm.FINAL_BASELINE_FILENAME
    frozen_lstm.save_frozen_lstm(checkpoint, models)
    np.savez(baselines, **run["baselines"])
    frozen_lstm._FROZEN_MODEL_CACHE.update(key=None, models=None, metadata=None)
    frozen_lstm._FROZEN_BASELINE_CACHE.update(key=None, parameters=None)
    reloaded, _ = frozen_lstm.load_frozen_lstm(checkpoint)
    for model, restored in zip(models, reloaded, strict=True):
        assert all(torch.equal(value, restored.state_dict()[key])
                   for key, value in model.state_dict().items())
    weights_bytes = checkpoint.stat().st_size + baselines.stat().st_size
    assert weights_bytes <= 25 * 1024**2

    checks = []
    for point in run["reference_predictions"].itertuples(index=False):
        prefix = {"AAPL": raw.iloc[:int(point.row_id) + 1]}
        assert prefix["AAPL"].Dt.iloc[-1] == point.input_date
        nn = final_model.predict_next(prefix)
        linear = frozen_lstm.predict_frozen_baselines(prefix)
        np.testing.assert_allclose(nn, point.pred_lstm_mean, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(linear["B1"], point.pred_B1, atol=1e-12, rtol=0)
        assert linear["mean"] == point.pred_mean
        checks.append(dict(input_date=point.input_date,
                           lstm_abs_difference=abs(nn - point.pred_lstm_mean),
                           B1_abs_difference=abs(linear["B1"] - point.pred_B1)))
    run["loading_checks"] = pd.DataFrame(checks)
    run["setting_check"] = pd.DataFrame([
        {"setting": "LSTM epochs", "current_fold4": int(epochs),
         "fixed_refit": run["metadata"]["selected_epochs"]},
        {"setting": "B1 alpha", "current_fold4": float(alpha),
         "fixed_refit": run["baselines"]["alpha"]},
    ])
    run["setting_check"]["matches"] = (
        run["setting_check"].current_fold4 == run["setting_check"].fixed_refit)
    run["weights_bytes"] = weights_bytes
    return run


def _strategy_folds(train, ticker):
    """Each fold has pre-decision history, a preceding close and a fresh cash start."""
    raw = _development(train, ticker)
    by_fold = {}
    for fold, first, last, n in o3_transfer.EXPECTED_FOLDS:
        target_dates = raw.loc[raw.Dt.between(first, last), "Dt"]
        assert len(target_dates) == n and target_dates.iloc[0] == pd.Timestamp(first)
        assert target_dates.iloc[-1] == pd.Timestamp(last)
        decision = raw.Dt.iloc[target_dates.index[0] - 1]
        if ticker == "AAPL":
            result = volatility_strategy.evaluate_fold({"AAPL": raw}, decision, last, seed=0)
        else:
            result = o3_transfer.evaluate_ticker_fold(raw, ticker, decision, last, verbose=False)
        assert result["daily"].index.equals(pd.DatetimeIndex(target_dates))
        assert result["positions"].index[0] == decision
        assert result["daily"].held.iloc[0] == result["positions"].iloc[0, 0]
        by_fold[fold] = result
    return by_fold


def _official(by_ticker):
    rows = []
    for ticker, folds in by_ticker.items():
        for fold, result in folds.items():
            for arm, key in [("strategy", "summary"), ("costed_buy_hold", "baseline_summary")]:
                rows.append(dict(ticker=ticker, fold=fold, arm=arm, **result[key]))
    return pd.DataFrame(rows)


def _lagged(result):
    return given.evaluate_strategy(result["positions"], result["prices"],
                                   extra_lag=1, verbose=False, seed=0)


def s001(train):
    """Apply the unchanged rule and costed holding benchmark on all four folds."""
    folds = _strategy_folds(train, "AAPL")
    report = strategy_reporting.evaluate_strategy_folds(folds)
    report["official"] = _official({"AAPL": folds})
    report["lag"] = pd.DataFrame([dict(fold=k, **_lagged(result)) for k, result in folds.items()])
    return report


def o3(train):
    """Recompute all four development transfers with matching calendar blocks."""
    by_ticker = {ticker: _strategy_folds(train, ticker) for ticker in o3_transfer.TICKERS}
    report = o3_transfer.summarize_transfer(by_ticker)
    report["official"] = _official(by_ticker)
    return report


def evaluate_holdout(train, sample):
    """Reproduce the fixed comparison on the already evaluated calendar year."""
    _here()
    prior = train["AAPL"].tail(final_refit.CONFIG["lookback"])
    test = sample["AAPL"]
    assert prior.Dt.iloc[-1] < test.Dt.iloc[0] and test.Dt.dt.year.eq(2024).all()
    raw = pd.concat([prior, test], ignore_index=True)
    start, end = test.Dt.iloc[0], test.Dt.iloc[-1]
    result = final_evaluation.evaluate_regression(raw, target_start=start, target_end=end)
    pred = result["predictions"]
    assert result["skipped_targets"].empty
    assert pred.target_date.tolist() == test.Dt.tolist()
    assert pred.input_date.iloc[0] == prior.Dt.iloc[-1]
    result.update(final_evaluation.evaluate_losses(pred))
    strategy = volatility_strategy.evaluate_fold({"AAPL": raw}, prior.Dt.iloc[-1], end, seed=0)
    daily = strategy["daily"]
    benchmark = strategy["baseline_daily"]
    assert daily.index.equals(pd.DatetimeIndex(test.Dt))
    idx = strategy["positions"].index.get_indexer(daily.index)
    np.testing.assert_array_equal(idx, np.arange(1, len(test) + 1))
    interval = strategy_reporting.paired_sharpe_interval(
        daily.net_return, benchmark.net_return, row_ids=idx, ci_scope="fixed test-year reproduction")
    result["strategy"] = strategy
    result["lag"] = _lagged(strategy)
    result["strategy_comparison"] = pd.DataFrame([dict(
        n=len(daily), model_sharpe=interval["model"], baseline_sharpe=interval["baseline"],
        sharpe_difference=interval["difference"], ci_low=interval["ci_low"], ci_high=interval["ci_high"],
        model_exposure=float(daily.held.mean()), baseline_exposure=float(benchmark.held.mean()),
        model_realized_vol=float(daily.net_return.std(ddof=1) * np.sqrt(252)),
        baseline_realized_vol=float(benchmark.net_return.std(ddof=1) * np.sqrt(252)),
        model_return=strategy["summary"]["cumulative_return"],
        baseline_return=strategy["baseline_summary"]["cumulative_return"],
        model_drawdown=strategy["summary"]["max_drawdown"],
        baseline_drawdown=strategy["baseline_summary"]["max_drawdown"],
    )])
    return result
