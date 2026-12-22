"""Final model entry point plus the causal features shared with the notebook.

Row d uses observations through d and describes the input for predicting d+1.
Dates and raw price levels are excluded. predict_next(history) runs the refitted
three-seed LSTM saved by the notebook in final_model_lstm.pt (see frozen_lstm.py).
"""

import numpy as np
import pandas as pd

FEATURE_VERSION = "F002"
VOLUME_WINDOW = 20
NN_WINDOW = 60
EFFECTIVE_LOOKBACK = NN_WINDOW + VOLUME_WINDOW
RANGE_EPSILON = 1e-8  # Fixed on the dimensionless range, before any feature run.

FEATURE_NAMES = (
    "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_4", "return_lag_5",
    "abs_return", "mean_abs_return_5", "mean_abs_return_20", "realized_vol_20",
    "relative_volume", "volume_return_interaction", "log_range",
    "log_range_lag_1", "mean_log_range_5", "mean_log_range_20",
)
FEATURE_COLUMNS = FEATURE_NAMES + tuple(name + "_mask" for name in FEATURE_NAMES) + ("volume_event_mask",)


def _numeric(frame, column):
    """Copy a numeric column into positional order; an absent column is missing."""
    source = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
    values = pd.to_numeric(source, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(values, index=pd.RangeIndex(len(frame)), dtype=float)


def _ticker_features(frame):
    """Prepare one ticker without filling raw observations or changing the input."""
    close = _numeric(frame, "Close")
    factor = _numeric(frame, "Factor")
    dividend = _numeric(frame, "Div")
    high, low = _numeric(frame, "High"), _numeric(frame, "Low")
    volume = _numeric(frame, "Volume")
    previous_close = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw_return = (close * factor + dividend) / previous_close - 1.0
    valid_return = (
        (close > 0) & (previous_close > 0) & (factor > 0)
        & np.isfinite(close) & np.isfinite(previous_close)
        & np.isfinite(factor) & np.isfinite(dividend) & np.isfinite(raw_return)
    )
    raw_return = raw_return.where(valid_return)
    # Rolling return controls use unfilled returns: pre-listing zeros are not data.
    values = {f"return_lag_{lag}": raw_return.shift(lag - 1) for lag in range(1, 6)}
    values["abs_return"] = raw_return.abs()
    for window in (5, 20):
        values[f"mean_abs_return_{window}"] = raw_return.abs().rolling(window, min_periods=window).mean()
    values["realized_vol_20"] = raw_return.rolling(20, min_periods=20).std(ddof=1)

    # An event at j masks j..j+19. The denominator at j+20 is entirely post-event.
    event = (factor > 1.0001).fillna(False)
    event_mask = event.rolling(VOLUME_WINDOW, min_periods=1).max().fillna(0).astype(bool)
    valid_volume = volume.where((volume > 0) & np.isfinite(volume))
    past_median = valid_volume.shift(1).rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW).median()
    unknown_factor = (~np.isfinite(factor) | (factor <= 0)).rolling(VOLUME_WINDOW, min_periods=1).max().astype(bool)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        relative_volume = np.log(valid_volume / past_median)
    relative_volume = relative_volume.where(~event_mask & ~unknown_factor)
    values["relative_volume"] = relative_volume
    values["volume_return_interaction"] = relative_volume * raw_return

    # Keep unavailable ranges missing inside rolling windows; floor valid zeros only.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw_range = (high - low) / close
    valid_range = (
        np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
        & (high > 0) & (low > 0) & (close > 0) & np.isfinite(raw_range)
        & (high >= low)
    )
    zero_range = valid_range & high.eq(low)
    range_mask = ~valid_range | zero_range
    safe_range = raw_range.where(valid_range).mask(zero_range, RANGE_EPSILON)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_range = np.log(safe_range)
        # A positive ratio can underflow to zero; it is not an observed zero range.
        underflow = valid_range & (high > low) & raw_range.eq(0)
        log_range.loc[underflow] = np.log((high - low).loc[underflow]) - np.log(close.loc[underflow])
    values["log_range"] = log_range
    values["log_range_lag_1"] = log_range.shift(1)
    extra_masks = {
        "log_range": range_mask,
        "log_range_lag_1": range_mask.shift(1, fill_value=True),
    }
    for window in (5, 20):
        name = f"mean_log_range_{window}"
        values[name] = log_range.rolling(window, min_periods=window).mean()
        extra_masks[name] = range_mask.rolling(window, min_periods=1).max().astype(bool)

    result, masks = {}, {}
    for name in FEATURE_NAMES:
        raw = values[name]
        invalid = ~np.isfinite(raw)
        # A floored range remains log(epsilon); its mask identifies the floor.
        result[name] = raw.where(~invalid, 0.0).astype(float)
        masks[name + "_mask"] = (invalid | extra_masks.get(name, False)).astype(float)
    result.update(masks)
    result["volume_event_mask"] = event_mask.astype(float)
    return pd.DataFrame(result, columns=FEATURE_COLUMNS, index=pd.RangeIndex(len(frame)))


def compute_features(history):
    """Return {ticker: finite feature DataFrame}, without reading files or fitting.

    Inputs are chronological DataFrames through the latest observed day. Output
    row positions match input row positions, with a fresh RangeIndex per ticker.
    The 15 values, 15 masks and one event-only flag have a fixed column order.
    Masks indicate missing/insufficient/event-suppressed inputs or floored ranges;
    Unavailable values become zero; only valid zero ranges use log(epsilon).
    Rolling ranges require complete windows of available observations.
    Empty histories/frames and all-missing tickers retain the same finite schema.
    No cross-ticker alignment, date features, scaling fit or target shift occurs.
    """
    return {ticker: _ticker_features(frame) for ticker, frame in history.items()}


# Fixed unit choices; S1b was selected after inspecting fold-1 training spreads.
# No standard deviation is fitted or used as a scaling coefficient.
RIDGE_SCALE_VERSION = "S1b"
RIDGE_S1_MULTIPLIERS = {
    **{f"return_lag_{lag}": 100.0 for lag in range(1, 6)},
    "abs_return": 100.0,
    "mean_abs_return_5": 100.0,
    "mean_abs_return_20": 100.0,
    "realized_vol_20": 100.0,
    "volume_return_interaction": 100.0,
}
RIDGE_S1B_MULTIPLIERS = {
    **RIDGE_S1_MULTIPLIERS,
    "relative_volume": 3.0,
    "log_range": 2.0,
    "mean_log_range_5": 2.0,
    "mean_log_range_20": 2.0,
}
_RIDGE_LAGS = tuple(f"return_lag_{lag}" for lag in range(1, 6))
_RIDGE_P = _RIDGE_LAGS + ("abs_return", "mean_abs_return_5", "mean_abs_return_20", "realized_vol_20")
_RIDGE_A = ("abs_return", "mean_abs_return_5", "mean_abs_return_20")
_RIDGE_T = ("log_range", "mean_log_range_5", "mean_log_range_20")


def _with_masks(names):
    return names + tuple(name + "_mask" for name in names)


_RIDGE_PRICE = _with_masks(_RIDGE_P) + ("relative_volume_mask", "volume_return_interaction_mask")
_RIDGE_MAGNITUDE = _with_masks(_RIDGE_A) + ("relative_volume_mask",)
_RIDGE_RANGE = _with_masks(_RIDGE_A + _RIDGE_T) + ("relative_volume_mask",)
RIDGE_HEAD_COLUMNS = {
    "B1": _with_masks(_RIDGE_LAGS),
    "M_P": _RIDGE_PRICE,
    "M_PV": _RIDGE_PRICE + ("relative_volume", "volume_return_interaction"),
    "M_V": ("relative_volume", "relative_volume_mask"),
    "M_R": _RIDGE_MAGNITUDE,
    "M_RV": _RIDGE_MAGNITUDE + ("relative_volume",),
    "M_V_range": ("relative_volume", "relative_volume_mask"),
    "M_R_range": _RIDGE_RANGE,
    "M_RV_range": _RIDGE_RANGE + ("relative_volume",),
}
RIDGE_HEAD_TARGETS = {
    "B1": "simple_return", "M_P": "simple_return", "M_PV": "simple_return",
    "M_V": "absolute_return", "M_R": "absolute_return", "M_RV": "absolute_return",
    "M_V_range": "log_range", "M_R_range": "log_range", "M_RV_range": "log_range",
}


def scale_features_s1(features):
    """Reproduce the historical S1 diagnostic; current experiments use S1b."""
    return scale_ridge_features(features, scale_version="S1")


def scale_features_s1b(features):
    """Use the approved fixed units; interaction and unused range lag unchanged."""
    return scale_ridge_features(features, scale_version="S1b")


def scale_ridge_features(features, *, scale_version=RIDGE_SCALE_VERSION):
    """Copy F002 features with explicitly versioned, fixed unit multipliers."""
    versions = {"S1": RIDGE_S1_MULTIPLIERS, "S1b": RIDGE_S1B_MULTIPLIERS}
    if scale_version not in versions:
        raise ValueError(f"Unknown scale version: {scale_version}")
    scaled = features.copy(deep=True)
    for name, multiplier in versions[scale_version].items():
        scaled[name] = scaled[name] * multiplier
    return scaled


def select_ridge_inputs(scaled_features):
    """Select the nine approved column lists without adding targets or dates."""
    return {head: scaled_features.loc[:, list(columns)].copy()
            for head, columns in RIDGE_HEAD_COLUMNS.items()}


def compute_ridge_inputs(history, *, scale_version=RIDGE_SCALE_VERSION):
    """Return nine causal AAPL designs under the named units, without fitting."""
    frame = history.get("AAPL", pd.DataFrame())
    features = compute_features({"AAPL": frame})["AAPL"]
    return select_ridge_inputs(scale_ridge_features(features, scale_version=scale_version))


# First neural-network experiment: preserve the approved M_PV feature manifest.
GRU_FEATURE_COLUMNS = RIDGE_HEAD_COLUMNS["M_PV"]
GRU_VOLUME_COLUMNS = ("relative_volume", "volume_return_interaction")


def compute_gru_inputs(history, *, variant="full"):
    """Prepare the same 22 causal columns for GRU training and inference.

    The control keeps the shared missingness flags and allocated input size,
    but zeroes the two continuous volume values. Thus it removes continuous
    volume information, not all information related to volume availability.
    """
    if variant not in ("full", "without_continuous_volume"):
        raise ValueError(f"Unknown GRU variant: {variant}")
    frame = history.get("AAPL", pd.DataFrame())
    raw_features = compute_features({"AAPL": frame})["AAPL"]
    inputs = scale_ridge_features(raw_features, scale_version="S1b").loc[:, list(GRU_FEATURE_COLUMNS)].copy()
    if variant == "without_continuous_volume":
        inputs.loc[:, list(GRU_VOLUME_COLUMNS)] = 0.0
    return inputs


def predict_next(history):
    """Predict with the selected, frozen three-seed LSTM in raw return units."""
    from frozen_lstm import predict_frozen_next
    return predict_frozen_next(history)
