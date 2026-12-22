"""S001 approved development rule: causal AAPL volatility targeting.

The human approved this exact rule and its development backtest before the
first course-data strategy outcomes. Its constants remain fixed. The rule
uses past returns, not the final LSTM or volume, and does not test volume's
incremental information. No function opens Data/ or performs model fitting.
"""
import numpy as np
import pandas as pd

import evaluate_strategy as given


PROPOSAL_VERSION = "S001"
PROPOSAL_STATUS = "approved_development_protocol"
VOL_WINDOW = 20
RAW_LOOKBACK = VOL_WINDOW + 1
ANNUALIZATION = 252
TARGET_ANNUAL_VOL = 0.10
VOL_FLOOR = 1e-8
REQUIRED_COST_BP = 5.0


def _aapl_frame(history):
    if not isinstance(history, dict):
        raise TypeError("Supply history as a ticker-to-DataFrame dictionary")
    raw = history.get("AAPL", pd.DataFrame())
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("AAPL history must be a DataFrame")
    raw = raw.copy(deep=True).reset_index(drop=True)
    if raw.empty:
        if "Dt" not in raw:
            raw["Dt"] = pd.Series(dtype="datetime64[ns]")
        return raw
    if "Dt" not in raw:
        raise ValueError("AAPL history requires Dt")
    raw["Dt"] = pd.to_datetime(raw.Dt, errors="raise")
    if raw.Dt.isna().any() or not raw.Dt.is_unique or not raw.Dt.is_monotonic_increasing:
        raise ValueError("AAPL dates must be valid, sorted and unique")
    return raw


def _valid_simple_returns(raw):
    def numeric(name):
        source = raw[name] if name in raw else pd.Series(np.nan, index=raw.index)
        return pd.to_numeric(source, errors="coerce").astype(float)

    close, factor, dividend = (numeric(name) for name in ("Close", "Factor", "Div"))
    previous = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        returns = (close * factor + dividend) / previous - 1.0
    valid = ((close > 0) & (previous > 0) & (factor > 0)
             & np.isfinite(close) & np.isfinite(previous) & np.isfinite(factor)
             & np.isfinite(dividend) & np.isfinite(returns))
    return returns.where(valid)


def compute_positions(history):
    """Return date-indexed AAPL weights decided at each day's close.

    Twenty contiguous valid returns through d require 21 raw rows through d.
    Missing/incomplete windows give zero exposure; a valid zero-volatility
    window gives full exposure. The supplied evaluator applies the one-day lag,
    so this function deliberately does not shift the positions itself.
    """
    raw = _aapl_frame(history)
    returns = _valid_simple_returns(raw)
    annual_vol = returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=1) * np.sqrt(ANNUALIZATION)
    valid = np.isfinite(annual_vol) & annual_vol.ge(0)
    weights = (TARGET_ANNUAL_VOL / annual_vol.clip(lower=VOL_FLOOR)).clip(lower=0.0, upper=1.0)
    weights = weights.where(valid, 0.0).to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all():
        raise FloatingPointError("Proposed strategy weights must be finite")
    return pd.DataFrame({"AAPL": weights}, index=pd.DatetimeIndex(raw.Dt, name="Dt"))


def annualized_sharpe(net_returns):
    """Use the same zero-cash-return/sample-standard-deviation convention as given."""
    returns = pd.Series(net_returns, dtype=float)
    if returns.empty or not np.isfinite(returns).all():
        raise ValueError("Sharpe requires a nonempty finite daily net-return series")
    deviation = returns.std(ddof=1)
    return float(returns.mean() / deviation * np.sqrt(ANNUALIZATION)) if deviation > 0 else 0.0


def given_net_series(positions, prices):
    """Expose daily evidence by delegating trading arithmetic to given helpers.

    The date-window construction mirrors the given public evaluator so its
    initial purchase cost, missing-price policy and end-of-period convention
    are preserved. Position clipping, one-day lag, transaction costs and ruin
    handling themselves are performed only by the unchanged given functions.
    """
    if given.COST_BP != REQUIRED_COST_BP:
        raise ValueError("The required given transaction cost must remain five basis points")
    if list(positions.columns) != ["AAPL"] or set(prices) != {"AAPL"}:
        raise ValueError("The S001 proposal is an AAPL-only comparison")
    if (positions.empty or positions.index.hasnans or not positions.index.is_unique
            or not positions.index.is_monotonic_increasing
            or not np.isfinite(positions.to_numpy(dtype=float)).all()):
        raise ValueError("Positions must be finite with valid unique chronological dates")
    returns = given._returns(prices)
    first, last = positions.index.min(), positions.index.max()
    calendar = returns.index
    after = calendar[calendar > last]
    stop = after[0] if len(after) else last
    window = calendar[(calendar > first) & (calendar <= stop)]
    if len(window) == 0 or first not in calendar:
        raise ValueError("Prices must include the first decision close and a later target")
    subset = calendar[(calendar >= first) & (calendar <= stop)]
    held, clipped = given._held(positions, returns.loc[subset, ["AAPL"]], extra_lag=0)
    held, target_returns = held.loc[window], returns.loc[window, ["AAPL"]]
    net, equity, turnover, ruin = given._run(held, target_returns, given.COST_BP)
    if not np.isfinite(net.to_numpy()).all() or not np.isfinite(equity.to_numpy()).all():
        raise FloatingPointError("The given evaluator produced non-finite net returns or equity")
    daily = pd.DataFrame({
        "simple_return": target_returns.AAPL,
        "held": held.AAPL,
        "turnover": turnover,
        "net_return": net,
        "equity": equity,
    })
    return dict(daily=daily, clipped_days=int(clipped),
                ruin_date=None if ruin is None else str(ruin.date()))


def _assert_public_agreement(summary, evidence):
    daily = evidence["daily"]
    actual = np.array([
        daily.equity.iloc[-1] - 1,
        (daily.equity / daily.equity.cummax() - 1).min(),
        daily.equity.min(),
        annualized_sharpe(daily.net_return),
        (daily.held.abs() > 0).mean(),
        daily.turnover.sum() / max(len(daily) / 252, 1e-9),
    ], dtype=float)
    recorded = np.array([summary[name] for name in (
        "cumulative_return", "max_drawdown", "lowest_equity", "sharpe",
        "time_in_market", "turnover_per_year")], dtype=float)
    if not np.allclose(actual, recorded, rtol=1e-12, atol=1e-14):
        raise AssertionError("Daily net-return evidence does not match the given public evaluator")
    if (summary["days"] != len(daily) or summary["first_day"] != str(daily.index[0].date())
            or summary["last_day"] != str(daily.index[-1].date())
            or summary["clipped_days"] != evidence["clipped_days"]
            or summary["ruin_date"] != evidence["ruin_date"]):
        raise AssertionError("Dates, clipping or ruin differ from the given evaluator")


def evaluate_fold(prices, decision_start, target_end, *, verbose=False, seed=0):
    """Evaluate one supplied fold, including the close preceding its first target.

    Supply earlier rows for the volatility context. Each fold starts from cash,
    as the given evaluator does. The primary benchmark is an all-one AAPL
    position sent through that same cost model, including its entry fee. The
    given public report's fee-free buy_hold_return remains available separately.
    No supplied value is tuned, selected or written to disk by this function.
    """
    raw = _aapl_frame(prices)
    if raw.empty or not {"Close", "Factor", "Div"}.issubset(raw.columns):
        raise ValueError("Evaluation requires AAPL prices and Factor/Div columns")
    start, end = pd.Timestamp(decision_start), pd.Timestamp(target_end)
    if pd.isna(start) or pd.isna(end) or not start < end:
        raise ValueError("The first decision must precede the final target")
    if start not in set(raw.Dt) or end not in set(raw.Dt):
        raise ValueError("Both evaluation endpoints must be observed trading dates")
    prefix = raw.loc[raw.Dt <= end].copy()
    positions = compute_positions({"AAPL": prefix}).loc[start:end].copy()
    price_window = {"AAPL": prefix.loc[prefix.Dt >= start].reset_index(drop=True)}
    baseline_positions = pd.DataFrame(1.0, index=positions.index, columns=["AAPL"])
    summary = given.evaluate_strategy(positions, price_window, verbose=verbose, extra_lag=0, seed=seed)
    baseline_summary = given.evaluate_strategy(baseline_positions, price_window, verbose=False, extra_lag=0, seed=seed)
    strategy_evidence = given_net_series(positions, price_window)
    baseline_evidence = given_net_series(baseline_positions, price_window)
    _assert_public_agreement(summary, strategy_evidence)
    _assert_public_agreement(baseline_summary, baseline_evidence)
    if not strategy_evidence["daily"].index.equals(baseline_evidence["daily"].index):
        raise AssertionError("Strategy and buy-and-hold must have the same target dates")
    return dict(
        proposal=PROPOSAL_VERSION, status=PROPOSAL_STATUS,
        positions=positions, baseline_positions=baseline_positions, prices=price_window,
        summary=summary, baseline_summary=baseline_summary,
        daily=strategy_evidence["daily"], baseline_daily=baseline_evidence["daily"],
        metric="after-cost annualized Sharpe, zero cash return",
        model=float(summary["sharpe"]), baseline=float(baseline_summary["sharpe"]),
        difference=float(summary["sharpe"] - baseline_summary["sharpe"]),
        higher_is_better=True, n=int(summary["days"]),
        uncertainty="No CI computed here; supplied net-return pairs support a later paired block bootstrap",
        trade_note="Completed trades count exits/flips, not rebalances; a continuously positive position can have zero completed trades",
    )
