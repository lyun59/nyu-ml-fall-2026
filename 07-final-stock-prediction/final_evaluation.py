"""Frozen regression evaluation on caller-supplied data; no market-file reads.

The evaluator does not fit, select, or modify a model. Full-sample intervals
reproduce the teacher's paired model-minus-baseline loss bootstrap. The
predeclared tail sensitivity retains original-calendar gaps and conditions on
the chosen exclusions; short remaining segments are kept whole.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch

import final_model
import frozen_lstm


BLOCK_LENGTH = 20
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 0
LSTM_ATOL = 1e-8
LSTM_RTOL = 1e-6
B1_ATOL = 1e-12
MODEL_NAMES = ("lstm", "zero", "B1", "mean")
COMPARISONS = (("lstm", "zero"), ("lstm", "B1"), ("lstm", "mean"), ("mean", "zero"))
REQUIRED_INPUT_COLUMNS = ("Dt", "Close", "Factor", "Div", "Volume")


def _history_frame(history, target_start, target_end):
    if isinstance(history, dict):
        if set(history) != {"AAPL"}:
            raise ValueError("Evaluation accepts only supplied AAPL history")
        history = history["AAPL"]
    if not isinstance(history, pd.DataFrame):
        raise TypeError("history must be an AAPL DataFrame or an AAPL-only mapping")
    missing = set(REQUIRED_INPUT_COLUMNS).difference(history.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")
    frame = history.copy(deep=True).reset_index(drop=True)
    dates = pd.DatetimeIndex(pd.to_datetime(frame.Dt, errors="raise"))
    if dates.tz is not None or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("History dates must be unique, ordered, finite and timezone-naive")
    start, end = pd.Timestamp(target_start), pd.Timestamp(target_end)
    if pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None or start > end:
        raise ValueError("Explicit target bounds must be ordered finite dates")
    if len(dates) == 0 or dates[-1] > end:
        raise ValueError("Supplied history must end no later than target_end")
    target_rows = np.flatnonzero((dates >= start) & (dates <= end))
    if len(target_rows) == 0 or target_rows[0] < 80:
        raise ValueError("The first requested target requires at least 80 preceding raw rows")
    frame["Dt"] = dates
    return frame, dates, target_rows


def _valid_returns(frame):
    numeric = {name: pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
               for name in ("Close", "Factor", "Div")}
    close, factor, dividend = (numeric[name] for name in ("Close", "Factor", "Div"))
    previous = np.r_[np.nan, close[:-1]]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = (close * factor + dividend) / previous - 1.0
    bad = {
        "invalid_close": ~np.isfinite(close) | (close <= 0),
        "invalid_preceding_close": ~np.isfinite(previous) | (previous <= 0),
        "invalid_factor": ~np.isfinite(factor) | (factor <= 0),
        "invalid_dividend": ~np.isfinite(dividend),
        "nonfinite_return": ~np.isfinite(values),
    }
    valid = ~np.logical_or.reduce(list(bad.values()))
    return values, valid, bad


def evaluate_regression(history, *, target_start, target_end, progress=None):
    """Predict valid next-day targets using strict preceding-day prefixes.

    Returns predictions, skipped_targets and a one-row sanity DataFrame. The
    sanity table contains agreement checks only, not predictive scores. Raw
    labels are never filled. row_id retains the position in the supplied,
    unfiltered calendar. All four predictions use exactly the same valid rows.
    """
    frame, dates, requested = _history_frame(history, target_start, target_end)
    y, valid, reasons = _valid_returns(frame)
    rows = requested[valid[requested]]
    skipped = pd.DataFrame([
        dict(row_id=int(j), target_date=dates[j], input_date=dates[j - 1],
             reason=";".join(name for name, bad in reasons.items() if bad[j]))
        for j in requested if not valid[j]
    ], columns=["row_id", "target_date", "input_date", "reason"])
    if len(rows) == 0:
        raise ValueError("No valid required-formula target returns in the requested period")
    predictions = []
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for k, j in enumerate(rows):
            prefix = {"AAPL": frame.iloc[:j].copy(deep=True)}
            lstm = float(final_model.predict_next(prefix))
            baselines = frozen_lstm.predict_frozen_baselines(prefix)
            values = {"lstm": lstm, **{name: float(baselines[name]) for name in ("zero", "B1", "mean")}}
            if not np.isfinite(list(values.values())).all() or values["zero"] != 0.0:
                raise ValueError("Frozen inference returned an invalid prediction or nonzero zero baseline")
            record = dict(row_id=int(j), target_date=dates[j], input_date=dates[j - 1], y=float(y[j]))
            for name in MODEL_NAMES:
                record["pred_" + name] = values[name]
                record["loss_" + name] = float((y[j] - values[name]) ** 2)
            predictions.append(record)
            if progress is not None:
                progress(dict(completed=k + 1, total=len(rows), target_date=dates[j].isoformat()))
        table = pd.DataFrame(predictions)

        # Independent vectorized path uses the shared causal features on the
        # complete supplied calendar, then selects the same preceding windows.
        full = final_model.compute_gru_inputs({"AAPL": frame}, variant="full")
        windows = np.stack([full.iloc[j - 60:j].to_numpy(dtype=np.float32) for j in rows])
        if windows.shape != (len(rows), 60, 22) or not np.isfinite(windows).all():
            raise AssertionError("Vectorized LSTM inputs differ from the frozen shape/finite contract")
        base = Path(frozen_lstm.__file__).resolve().parent
        models, metadata = frozen_lstm.load_frozen_lstm(base / frozen_lstm.FINAL_CHECKPOINT_FILENAME)
        if len(models) != 3 or metadata["target_multiplier"] != 100.0:
            raise AssertionError("Sanity path requires the three frozen seeds and raw-return conversion")
        tensor = torch.from_numpy(windows)
        with torch.inference_mode():
            seed_predictions = [model(tensor).detach().cpu().numpy().astype(np.float64) for model in models]
        if any(value.shape != (len(rows),) for value in seed_predictions):
            raise AssertionError("Frozen models must return one scalar per target")
        vector_lstm = np.stack(seed_predictions).mean(axis=0) / 100.0
        np.testing.assert_allclose(table.pred_lstm, vector_lstm, atol=LSTM_ATOL, rtol=LSTM_RTOL,
                                   err_msg="Strict-prefix and vectorized LSTM predictions disagree")
        parameters = frozen_lstm.load_frozen_baselines(base / frozen_lstm.FINAL_BASELINE_FILENAME)
        b1 = final_model.compute_ridge_inputs({"AAPL": frame}, scale_version="S1b")["B1"]
        vector_b1 = b1.iloc[rows - 1].to_numpy(dtype=np.float64) @ parameters["coef"] + parameters["intercept"]
        np.testing.assert_allclose(table.pred_B1, vector_b1, atol=B1_ATOL, rtol=0,
                                   err_msg="Strict-prefix and vectorized B1 predictions disagree")
        np.testing.assert_array_equal(table.pred_mean.to_numpy(), np.full(len(rows), parameters["signed_mean"]))
        sanity = pd.DataFrame([dict(
            n_targets=len(requested), n_valid=len(rows), n_skipped=len(skipped),
            first_target=dates[rows[0]], last_target=dates[rows[-1]],
            lstm_max_abs_difference=float(np.max(np.abs(table.pred_lstm.to_numpy() - vector_lstm))),
            b1_max_abs_difference=float(np.max(np.abs(table.pred_B1.to_numpy() - vector_b1))),
            lstm_atol=LSTM_ATOL, lstm_rtol=LSTM_RTOL, b1_atol=B1_ATOL, b1_rtol=0.0,
            label_formula="(Close * Factor + Div) / previous_Close - 1",
            label_units="raw simple return", strict_prefix_agreement=True,
        )])
    finally:
        torch.set_num_threads(previous_threads)
    return dict(predictions=table, skipped_targets=skipped, sanity=sanity)


def _bootstrap_indices(row_ids, *, gap_aware):
    """Teacher loop for full data; segment-preserving loop for tail sensitivity."""
    ids = np.asarray(row_ids, dtype=np.int64)
    m = len(ids)
    if m == 0:
        raise ValueError("Cannot bootstrap an empty evaluation")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if not gap_aware:
        block = min(BLOCK_LENGTH, m)
        n_blocks = int(np.ceil(m / block))
        indices = np.empty((BOOTSTRAP_REPETITIONS, m), dtype=np.int64)
        for i in range(BOOTSTRAP_REPETITIONS):
            starts = rng.integers(0, m - block + 1, n_blocks)
            indices[i] = np.concatenate([np.arange(s, s + block) for s in starts])[:m]
        return indices, dict(n_segments=1, short_segments=int(m < BLOCK_LENGTH), effective_block=block)
    breaks = np.r_[0, np.flatnonzero(np.diff(ids) != 1) + 1, m]
    samples, short = [], 0
    for start, stop in zip(breaks[:-1], breaks[1:]):
        size = int(stop - start)
        if size < BLOCK_LENGTH:
            samples.append(np.tile(np.arange(start, stop), (BOOTSTRAP_REPETITIONS, 1)))
            short += 1
        else:
            n_blocks = (size + BLOCK_LENGTH - 1) // BLOCK_LENGTH
            starts = rng.integers(0, size - BLOCK_LENGTH + 1, size=(BOOTSTRAP_REPETITIONS, n_blocks))
            indices = (starts[:, :, None] + np.arange(BLOCK_LENGTH)).reshape(BOOTSTRAP_REPETITIONS, -1)[:, :size]
            samples.append(indices + start)
    return np.concatenate(samples, axis=1), dict(n_segments=len(samples), short_segments=short,
                                                effective_block=BLOCK_LENGTH)


def _validated_predictions(predictions):
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("Predictions must be an aligned DataFrame")
    names = ["row_id", "target_date", "input_date", "y"]
    names += [kind + name for name in MODEL_NAMES for kind in ("pred_", "loss_")]
    if set(names).difference(predictions.columns) or len(predictions) < 2:
        raise ValueError("At least two complete aligned prediction rows are required")
    frame = predictions.copy(deep=True).reset_index(drop=True)
    for date_column in ("target_date", "input_date"):
        frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
        dates = pd.DatetimeIndex(frame[date_column])
        if dates.tz is not None or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("Prediction dates must be ordered, unique and timezone-naive")
    ids = frame.row_id.to_numpy()
    if ids.dtype.kind not in "iu" or np.any(ids < 80) or np.any(np.diff(ids) <= 0):
        raise ValueError("row_id must retain increasing integer positions in the original raw calendar")
    if not (frame.input_date < frame.target_date).all():
        raise ValueError("Every input_date must strictly precede its target_date")
    numeric = ["y"] + [kind + name for name in MODEL_NAMES for kind in ("pred_", "loss_")]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Targets, predictions and losses must be finite; invalid targets must not be filled")
    if not frame.pred_zero.eq(0).all() or frame.pred_mean.nunique() != 1:
        raise ValueError("Zero and frozen mean references must remain fixed")
    for name in MODEL_NAMES:
        expected = (frame.y.to_numpy(dtype=float) - frame["pred_" + name].to_numpy(dtype=float)) ** 2
        np.testing.assert_allclose(frame["loss_" + name], expected, rtol=1e-12, atol=1e-18,
                                   err_msg=f"Stored raw loss is not aligned with {name}")
    return frame


def evaluate_losses(predictions):
    """Return fixed full/tail MSE, G and paired model-minus-baseline intervals.

    G_percent = 100 * (baseline MSE - candidate MSE) / baseline MSE.
    Negative loss differences favor the candidate. Point improvement and a CI
    excluding zero are distinct flags. The mean-versus-zero diagnostic is
    prespecified alongside the three required LSTM comparisons.
    """
    full = _validated_predictions(predictions)
    count = int(np.ceil(0.01 * len(full)))
    ranked = full.assign(abs_y=full.y.abs()).sort_values(["abs_y", "target_date"], ascending=[False, True], kind="mergesort")
    dropped = ranked.iloc[:count][["row_id", "target_date", "y", "abs_y"]].copy().reset_index(drop=True)
    dropped.insert(0, "tail_rank", np.arange(1, count + 1))
    trimmed = full.loc[~full.row_id.isin(dropped.row_id)].copy()
    loss_rows, comparison_rows, manifests = [], [], []
    for scope, frame in (("full", full), ("trimmed_1pct", trimmed)):
        indices, segments = _bootstrap_indices(frame.row_id.to_numpy(), gap_aware=scope != "full")
        identity = frame[["row_id", "target_date"]]
        identity_hash = hashlib.sha256(pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()).hexdigest()
        indices_hash = hashlib.sha256(np.ascontiguousarray(indices, dtype="<i8").tobytes()).hexdigest()
        ci_scope = "final frozen-model evaluation" if scope == "full" else "secondary conditional tail sensitivity"
        manifests.append(dict(scope=scope, n=len(frame), repetitions=BOOTSTRAP_REPETITIONS,
                              block_length=BLOCK_LENGTH, seed=BOOTSTRAP_SEED, index_key=identity_hash,
                              indices_hash=indices_hash, gap_aware=scope != "full", ci_scope=ci_scope,
                              shared_indices_all_comparisons=True,
                              sampling="teacher helper loop" if scope == "full" else "contiguous original-row segments; short segments retained whole",
                              **segments))
        for name in MODEL_NAMES:
            loss_rows.append(dict(scope=scope, model=name, n=len(frame),
                                  mse=float(frame["loss_" + name].mean()), units="raw simple-return squared"))
        for candidate, baseline in COMPARISONS:
            model_loss = frame["loss_" + candidate].to_numpy(dtype=float)
            baseline_loss = frame["loss_" + baseline].to_numpy(dtype=float)
            delta = model_loss - baseline_loss
            draws = delta[indices].mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            model_mse, baseline_mse = float(model_loss.mean()), float(baseline_loss.mean())
            difference = float(delta.mean())
            comparison_rows.append(dict(
                scope=scope, candidate=candidate, baseline=baseline, n=len(frame),
                model_mse=model_mse, baseline_mse=baseline_mse,
                G_percent=100.0 * (baseline_mse - model_mse) / baseline_mse if baseline_mse > 0 else np.nan,
                G_defined=baseline_mse > 0, loss_difference=difference, ci_low=float(low), ci_high=float(high),
                point_better=difference < 0, distinguishable=bool(low > 0 or high < 0),
                ci_favors_model=bool(high < 0), ci_favors_baseline=bool(low > 0),
                units="raw simple-return squared", difference_sign="candidate minus baseline; negative favors candidate",
                ci_scope=ci_scope, n_dropped=0 if scope == "full" else count,
            ))
    return dict(losses=pd.DataFrame(loss_rows), comparisons=pd.DataFrame(comparison_rows),
                dropped_dates=dropped, bootstrap_manifest=pd.DataFrame(manifests))
