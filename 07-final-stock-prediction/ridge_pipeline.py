"""Data preparation only: versioned inputs and unscaled next-row targets.

No estimator, statistics fitting, filesystem access or experiment is performed.
Dates are alignment metadata and never enter a design matrix.
"""
import numpy as np
import pandas as pd

from final_model import (compute_features, scale_ridge_features, select_ridge_inputs,
                         RIDGE_SCALE_VERSION, FEATURE_VERSION)


def prepare_ridge_data(history, *, scale_version=RIDGE_SCALE_VERSION):
    """Align input row d with the observed target at d+1, leaving missing labels NaN.

    A valid zero range is an observed floor, even though its F002 mask equals one.
    The final row has no observed next-day target and is excluded from this
    supervised assembly; compute_ridge_inputs still exposes that input row.
    """
    raw = history.get("AAPL", pd.DataFrame()).reset_index(drop=True)
    n = len(raw)
    if n and "Dt" not in raw:
        raise ValueError("AAPL Dt is required for target alignment")
    dates = pd.to_datetime(raw.get("Dt", pd.Series([], dtype="datetime64[ns]")))
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("AAPL dates must be valid, sorted and unique")

    features = compute_features({"AAPL": raw})["AAPL"]
    inputs = select_ridge_inputs(scale_ridge_features(features, scale_version=scale_version))
    simple_return = features["return_lag_1"].where(features["return_lag_1_mask"].eq(0))

    def numeric(name):
        source = raw[name] if name in raw else pd.Series(np.nan, index=raw.index)
        return pd.to_numeric(source, errors="coerce").astype(float)

    high, low, close = (numeric(name) for name in ("High", "Low", "Close"))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        range_ratio = (high - low) / close
    valid_range = (np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
                   & (high > 0) & (low > 0) & (close > 0) & (high >= low)
                   & np.isfinite(range_ratio))
    observed_targets = pd.DataFrame({
        "simple_return": simple_return,
        "absolute_return": simple_return.abs(),
        "log_range": features["log_range"].where(valid_range),
    })
    targets = observed_targets.iloc[1:].reset_index(drop=True)
    return {
        "feature_version": FEATURE_VERSION,
        "scale_version": scale_version,
        "dates": pd.DataFrame({
            "input_date": dates.iloc[:-1].reset_index(drop=True),
            "target_date": dates.iloc[1:].reset_index(drop=True),
        }),
        "X": {head: values.iloc[:-1].reset_index(drop=True) for head, values in inputs.items()},
        "targets": targets,
        "target_valid": np.isfinite(targets),
    }
