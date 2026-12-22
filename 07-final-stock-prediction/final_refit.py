"""The fixed PLAN001 production refit, operating only on supplied data.

This module neither opens market files nor performs model selection. It reuses
the reviewed L001 optimizer/epoch functions, fits three fresh full-input LSTMs
for nine epochs and fits B1 once. Independent loading and final freezing are
separate steps; these artifacts are not a new out-of-sample evaluation.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import sklearn
import torch

from final_model import compute_ridge_inputs, RIDGE_HEAD_COLUMNS
import lstm_pipeline as _lstm


EXPERIMENT_VERSION = "FR001"
TARGET_START = "2005-04-28"
TARGET_END = "2023-09-06"
EXPECTED_TARGETS = 4621
EXPECTED_RAW_ROWS = 4701
SEEDS = (0, 1, 2)
B1_COLUMNS = tuple(RIDGE_HEAD_COLUMNS["B1"])
CONFIG = dict(
    experiment=EXPERIMENT_VERSION, feature_version="F002", scale_version="S1b",
    architecture="LSTMReturnModel", variant="full", input_columns=list(_lstm.INPUT_COLUMNS),
    window=60, lookback=80, input_size=22, hidden_size=13, layers=1,
    dropout=0.1, parameter_count=1938, target_multiplier=100.0,
    seeds=list(SEEDS), epochs=9, epoch_selection="fixed L001 fold4 inner-selected count",
    optimizer="AdamW", learning_rate=0.001, weight_decay=0.001,
    bias_weight_decay=0.0, batch_size=64, gradient_clip=1.0, cpu_threads=1,
    train_start=TARGET_START, train_end=TARGET_END, n_train=EXPECTED_TARGETS,
    raw_rows=EXPECTED_RAW_ROWS, b1_columns=list(B1_COLUMNS), b1_alpha=10000.0,
    b1_solver="svd", b1_fit_intercept=True, b1_parameter_count=11,
    final_gap_start="2023-09-07", final_gap_end="2023-12-29", final_gap_rows=80,
    uses_validation_or_test_for_selection=False,
)
CONFIG_SHA256 = hashlib.sha256(json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _assert_training_contract():
    """Fail if a reused training function's configuration has changed."""
    current_hash = hashlib.sha256(json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if current_hash != CONFIG_SHA256:
        raise ValueError("The fixed final-refit configuration was mutated")
    keys = ("feature_version", "scale_version", "input_columns", "window", "lookback",
            "input_size", "hidden_size", "layers", "dropout", "parameter_count",
            "target_multiplier", "seeds", "optimizer", "learning_rate", "weight_decay",
            "bias_weight_decay", "batch_size", "gradient_clip", "cpu_threads")
    for key in keys:
        if CONFIG[key] != _lstm.CONFIG[key]:
            raise ValueError(f"Final refit must preserve L001 training setting: {key}")
    if tuple(RIDGE_HEAD_COLUMNS["B1"]) != B1_COLUMNS or len(B1_COLUMNS) != 10:
        raise ValueError("The original ten-column B1 contract changed")


def prepare_final_refit_data(history):
    """Align the unchanged LSTM and B1 designs on exactly the approved labels.

    The caller supplies the 4,701-row AAPL prefix ending 2023-09-06. The first
    80 rows supply context, leaving 4,621 targets. Missing labels are never
    filled; any lost target causes the strict final-period assertions to fail.
    """
    _assert_training_contract()
    if not isinstance(history, dict) or not isinstance(history.get("AAPL"), pd.DataFrame):
        raise ValueError("AAPL history must be supplied as a DataFrame")
    raw = history["AAPL"].reset_index(drop=True)
    if len(raw) != EXPECTED_RAW_ROWS or "Dt" not in raw:
        raise ValueError("Final refit requires exactly the approved 4,701-row prefix")
    dates = pd.to_datetime(raw.Dt, errors="raise")
    if (dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing
            or dates.ge("2024-01-01").any() or dates.iloc[-1] != pd.Timestamp(TARGET_END)):
        raise ValueError("Final fitting history must be chronological and end at 2023-09-06")
    data = _lstm.prepare_lstm_data({"AAPL": raw})
    designs = compute_ridge_inputs({"AAPL": raw}, scale_version="S1b")["B1"]
    if tuple(designs.columns) != B1_COLUMNS:
        raise ValueError("B1 column order differs from the frozen contract")
    data.update(
        B1_X=designs.iloc[data["dates"].row_id.to_numpy(dtype=int)].to_numpy(dtype=np.float64),
        B1_columns=B1_COLUMNS, raw_dates=dates.reset_index(drop=True), raw_row_count=len(raw),
    )
    _validate_final_data(data)
    return data


def _validate_final_data(data):
    _assert_training_contract()
    X, y, dates = _lstm._validate_data(data)
    if (len(y) != EXPECTED_TARGETS or data.get("raw_row_count") != EXPECTED_RAW_ROWS
            or dates.target_date.iloc[0] != pd.Timestamp(TARGET_START)
            or dates.target_date.iloc[-1] != pd.Timestamp(TARGET_END)
            or not np.array_equal(dates.row_id.to_numpy(), np.arange(79, 4700))):
        raise ValueError("Final target dates/counts/row identities differ from PLAN001")
    raw_dates = pd.Series(pd.to_datetime(data.get("raw_dates"), errors="raise")).reset_index(drop=True)
    if (len(raw_dates) != EXPECTED_RAW_ROWS or raw_dates.isna().any()
            or not raw_dates.is_unique or not raw_dates.is_monotonic_increasing
            or raw_dates.ge("2024-01-01").any()
            or not np.array_equal(raw_dates.iloc[80:].to_numpy(), dates.target_date.to_numpy())
            or not np.array_equal(raw_dates.iloc[79:-1].to_numpy(), dates.input_date.to_numpy())):
        raise ValueError("Input dates must be the actual preceding supplied row")
    B1_X = np.asarray(data.get("B1_X"), dtype=np.float64)
    if (tuple(data.get("B1_columns", ())) != B1_COLUMNS
            or B1_X.shape != (EXPECTED_TARGETS, 10) or not np.isfinite(B1_X).all()):
        raise ValueError("Finite B1 inputs must align with all 4,621 targets")
    nn_indices = [_lstm.INPUT_COLUMNS.index(name) for name in B1_COLUMNS]
    if not np.array_equal(X[:, -1, nn_indices], B1_X.astype(np.float32)):
        raise ValueError("B1 and the final LSTM time step do not use the same input day")
    return X, y, dates, B1_X


def run_final_refit(data, *, out_dir, progress=None):
    """Perform the four fixed fits once, journaling starts and interruptions.

    An existing fit journal is never resumed or overwritten. The caller must
    audit an interrupted attempt rather than silently repeating it. Only
    online training losses are recorded; reference predictions on three
    fitting windows are for independent loading, not performance evaluation.
    """
    X, y, dates, B1_X = _validate_final_data(data)
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "fits.csv").exists():
        raise FileExistsError("An existing final-refit journal must not be silently repeated")
    (destination / "config.json").write_text(json.dumps(CONFIG, indent=2, sort_keys=True) + "\n")
    callback = progress if progress is not None else lambda message: None
    fitting_mean = float(y.mean())
    mean_record = dict(kind="frozen_signed_mean_estimate", model_fits=0,
                       train_start=TARGET_START, train_end=TARGET_END,
                       n_train=len(y), constant=fitting_mean, test_year_accessed=False)
    (destination / "mean_reference.json").write_text(json.dumps(mean_record, indent=2, sort_keys=True) + "\n")
    fits, history, state_dicts, references = [], [], {}, []
    reference_rows = np.array([0, len(y) // 2, len(y) - 1], dtype=int)
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    active = None

    def snapshot():
        for name, records in (("fits", fits), ("history", history)):
            if records:
                temporary = destination / f".{name}.csv.tmp"
                pd.DataFrame(records).to_csv(temporary, index=False)
                temporary.replace(destination / f"{name}.csv")

    def start_fit(identifier, architecture, seed, params, epochs):
        record = dict(fit_id=identifier, experiment=EXPERIMENT_VERSION,
                      architecture=architecture, variant="full" if architecture == "LSTM" else "B1",
                      seed=seed, status="running", n_train=len(y), n_params=params,
                      train_start=TARGET_START, train_end=TARGET_END, training_mean=fitting_mean,
                      epochs_planned=epochs, epochs_completed=0, feature_version="F002",
                      scale_version="S1b", config_sha256=CONFIG_SHA256,
                      validation_used=False, test_year_accessed=False)
        fits.append(record)
        snapshot()
        return record

    try:
        tensor_X = torch.from_numpy(X)
        tensor_y = torch.from_numpy((y * 100.0).astype(np.float32))
        for seed in SEEDS:
            active = start_fit(f"FR001_LSTM_S{seed}", "LSTM", seed, 1938, 9)
            model, optimizer = _lstm._model_and_optimizer(seed, fitting_mean)
            for epoch in range(1, 10):
                loss = _lstm._train_epoch(model, optimizer, tensor_X, tensor_y, seed=seed, epoch=epoch)
                if not np.isfinite(loss):
                    raise FloatingPointError("Non-finite final-refit training loss")
                active["epochs_completed"] = epoch
                history.append(dict(fit_id=active["fit_id"], seed=seed, epoch=epoch,
                                    online_train_mse=float(loss), metric_scope="training updates only"))
                snapshot()
                callback(f"FR001 LSTM seed {seed}: epoch {epoch}/9 complete")
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if sum(value.numel() for value in state.values()) != 1938 or any(
                    not torch.isfinite(value).all().item() for value in state.values()):
                raise ValueError("Final LSTM state differs from the finite 1,938-parameter contract")
            state_dicts[active["fit_id"]] = state
            references.append(_lstm._predict(model, tensor_X[reference_rows]))
            temporary = destination / ".state_dicts.pt.tmp"
            torch.save(state_dicts, temporary)
            temporary.replace(destination / "state_dicts.pt")
            active["status"] = "complete"
            snapshot()

        active = start_fit("FR001_B1", "Ridge", "", 11, 0)
        ridge = Ridge(alpha=10000.0, solver="svd", fit_intercept=True)
        ridge.fit(B1_X, y)
        coefficient = np.asarray(ridge.coef_, dtype=np.float64)
        intercept = float(ridge.intercept_)
        if coefficient.shape != (10,) or not np.isfinite(coefficient).all() or not np.isfinite(intercept):
            raise FloatingPointError("B1 final parameters must be finite with ten coefficients")
        baselines = dict(coef=coefficient, intercept=intercept, signed_mean=fitting_mean,
                         alpha=10000.0, columns=np.asarray(B1_COLUMNS, dtype=str),
                         feature_version="F002", scale_version="S1b",
                         train_start=TARGET_START, train_end=TARGET_END, n_train=len(y))
        temporary = destination / ".baselines.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez(stream, **baselines)
        temporary.replace(destination / "baselines.npz")
        active["status"] = "complete"
        active["alpha"], active["solver"], active["fit_intercept"] = 10000.0, "svd", True
        snapshot()
        callback("FR001 B1: fixed alpha 10000 refit complete")

        reference = dates.iloc[reference_rows].copy().reset_index(drop=True)
        for seed, predicted in zip(SEEDS, references):
            reference[f"pred_lstm_seed{seed}"] = predicted
        reference["pred_lstm_mean"] = np.mean(np.stack(references), axis=0)
        reference["pred_B1"] = B1_X[reference_rows] @ coefficient + intercept
        reference["pred_mean"] = fitting_mean
        reference["purpose"] = "loading reproducibility on fitting windows; not validation"
        if not np.isfinite(reference.filter(regex="^pred_").to_numpy()).all():
            raise FloatingPointError("Non-finite loading reference predictions")
        reference.to_csv(destination / "reference_predictions.csv", index=False)
        if len(fits) != 4 or any(row["status"] != "complete" for row in fits) or len(history) != 27:
            raise AssertionError("The final-refit attempt count must be exactly four")
        metadata = dict(status="complete", stage="refit complete; independent checks and freeze still required",
                        experiment=EXPERIMENT_VERSION, config=deepcopy(CONFIG), config_sha256=CONFIG_SHA256,
                        actual_model_fits=4, neural_network_fits=3, ridge_fits=1, mean_estimates=1,
                        n_train=len(y), train_start=TARGET_START, train_end=TARGET_END,
                        target_units="raw signed simple return", training_mean=fitting_mean,
                        selected_epochs=9, seeds=list(SEEDS), new_selection_fits=0,
                        validation_metrics_computed=False, test_year_accessed=False, frozen_for_test=False,
                        device="cpu", torch_version=str(torch.__version__), sklearn_version=sklearn.__version__)
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        return dict(fits=pd.DataFrame(fits), history=pd.DataFrame(history), state_dicts=state_dicts,
                    baselines=baselines, mean_reference=mean_record,
                    reference_predictions=reference, metadata=metadata)
    except BaseException as error:
        if active is not None and active["status"] == "running":
            active["status"] = "failed"
            active["error_type"] = type(error).__name__
        raise
    finally:
        snapshot()
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)
