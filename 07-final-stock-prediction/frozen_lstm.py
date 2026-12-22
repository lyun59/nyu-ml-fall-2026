"""Frozen FR001 LSTM and baseline inference, independent of the notebook.

The selected network is fixed before the test year. This module does not read
market files, fit a model, update weights or download anything. All prediction
inputs come from the caller's preceding-day history.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from lstm_model import LSTMReturnModel


CHECKPOINT_VERSION = 1
FINAL_CHECKPOINT_FILENAME = "final_model_lstm.pt"
FINAL_BASELINE_FILENAME = "final_model_baselines.npz"
MAX_CHECKPOINT_BYTES = 25 * 1024 * 1024
FULL_COLUMNS = (
    "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_4", "return_lag_5",
    "abs_return", "mean_abs_return_5", "mean_abs_return_20", "realized_vol_20",
    "return_lag_1_mask", "return_lag_2_mask", "return_lag_3_mask", "return_lag_4_mask", "return_lag_5_mask",
    "abs_return_mask", "mean_abs_return_5_mask", "mean_abs_return_20_mask", "realized_vol_20_mask",
    "relative_volume_mask", "volume_return_interaction_mask", "relative_volume", "volume_return_interaction",
)
B1_COLUMNS = tuple(f"return_lag_{lag}" for lag in range(1, 6)) + tuple(f"return_lag_{lag}_mask" for lag in range(1, 6))
_FROZEN_MODEL_CACHE = {"key": None, "models": None, "metadata": None}
_FROZEN_BASELINE_CACHE = {"key": None, "parameters": None}


def _assert_feature_contract():
    from final_model import FEATURE_VERSION, RIDGE_SCALE_VERSION, RIDGE_HEAD_COLUMNS, NN_WINDOW, EFFECTIVE_LOOKBACK
    if (FEATURE_VERSION != "F002" or RIDGE_SCALE_VERSION != "S1b"
            or tuple(RIDGE_HEAD_COLUMNS["M_PV"]) != FULL_COLUMNS
            or tuple(RIDGE_HEAD_COLUMNS["B1"]) != B1_COLUMNS
            or NN_WINDOW != 60 or EFFECTIVE_LOOKBACK != 80):
        raise ValueError("Frozen inference requires the exact F002/S1b feature contract")


def required_frozen_metadata():
    _assert_feature_contract()
    return dict(
        status="frozen_for_test", experiment="FR001", selection_plan="PLAN001",
        architecture="LSTMReturnModel", feature_version="F002", scale_version="S1b",
        columns=list(FULL_COLUMNS), window=60, lookback=80, input_size=22,
        hidden_size=13, num_layers=1, dropout=0.1, n_params_per_seed=1938,
        target_multiplier=100.0, variant="full", seeds=[0, 1, 2], epochs=9,
        train_start="2005-04-28", train_end="2023-09-06", n_train=4621,
        final_gap_start="2023-09-07", final_gap_end="2023-12-29", final_gap_rows=80,
        test_year_accessed_at_freeze=False, parameters_update_at_prediction=False,
    )


def _exact_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_exact_value(a, b) for a, b in zip(actual, expected))
    return actual == expected


def save_frozen_lstm(path, models, extra_metadata=None):
    """Write three CPU state dicts with the approved final-refit contract.

    Extra provenance may describe the executed fit but cannot override any
    frozen choice. No development validation score is attached automatically.
    """
    metadata = required_frozen_metadata()
    if extra_metadata is not None:
        if not isinstance(extra_metadata, dict) or set(extra_metadata).intersection(metadata):
            raise ValueError("Extra provenance must not replace the frozen contract")
        # Plain finite JSON values remain loadable with torch weights_only=True.
        metadata.update(json.loads(json.dumps(extra_metadata, allow_nan=False)))
    models = list(models)
    if len(models) != 3:
        raise ValueError("FR001 requires exactly three declared seed models")
    states = []
    for model in models:
        if (not isinstance(model, LSTMReturnModel) or model.input_size != 22 or model.hidden_size != 13
                or model.dropout_probability != 0.1 or sum(p.numel() for p in model.parameters()) != 1938):
            raise ValueError("Model differs from the frozen LSTM architecture")
        state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if any(not torch.isfinite(tensor).all().item() for tensor in state.values()):
            raise ValueError("Cannot freeze non-finite LSTM weights")
        states.append(state)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(dict(checkpoint_version=CHECKPOINT_VERSION, metadata=metadata, state_dicts=states), temporary)
        if temporary.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("Final weights exceed 25 MB")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return metadata


def load_frozen_lstm(path):
    """Validate frozen provenance and load finite CPU weights without consuming RNG."""
    path = Path(path)
    if path.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise ValueError("Final weights exceed 25 MB")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported frozen LSTM checkpoint schema")
    metadata = payload.get("metadata")
    required = required_frozen_metadata()
    if not isinstance(metadata, dict) or any(not _exact_value(metadata.get(k), v) for k, v in required.items()):
        raise ValueError("Frozen LSTM metadata does not match PLAN001/FR001")
    states = payload.get("state_dicts")
    if not isinstance(states, list) or len(states) != 3:
        raise ValueError("Frozen LSTM requires exactly three state dictionaries")
    models = []
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        for state in states:
            if (not isinstance(state, dict) or any(not isinstance(t, torch.Tensor)
                    or not torch.isfinite(t).all().item() for t in state.values())):
                raise ValueError("Frozen LSTM state dictionaries must contain finite tensors")
            model = LSTMReturnModel(input_size=22, hidden_size=13, dropout=0.1)
            model.load_state_dict(state, strict=True)
            models.append(model.cpu().eval())
    return models, metadata


def _path_and_key(path, default_filename):
    path = Path(path) if path is not None else Path(__file__).resolve().parent / default_filename
    stat = path.stat()
    return path, (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _load_frozen(path=None):
    path, key = _path_and_key(path, FINAL_CHECKPOINT_FILENAME)
    if _FROZEN_MODEL_CACHE["key"] != key:
        models, metadata = load_frozen_lstm(path)
        _FROZEN_MODEL_CACHE.update(key=key, models=models, metadata=metadata)
    return _FROZEN_MODEL_CACHE["models"], _FROZEN_MODEL_CACHE["metadata"]


def _bounded_history(history):
    if not isinstance(history, dict):
        return None
    frame = history.get("AAPL")
    if not isinstance(frame, pd.DataFrame) or len(frame) < 80 or "Close" not in frame:
        return None
    latest = pd.to_numeric(pd.Series([frame["Close"].iloc[-1]]), errors="coerce").iloc[0]
    if not np.isfinite(latest) or latest <= 0:
        return None
    return frame.iloc[-80:].copy()


def predict_frozen_next(history, path=None):
    """Return the next raw simple-return prediction from the frozen seed mean.

    Unavailable or short inputs return zero. Missing or invalid checkpoint
    files raise a technical error rather than masquerading as valid forecasts.
    """
    from final_model import compute_gru_inputs
    bounded = _bounded_history(history)
    if bounded is None:
        return 0.0
    _assert_feature_contract()
    inputs = compute_gru_inputs({"AAPL": bounded}, variant="full").iloc[-60:].to_numpy(dtype=np.float32)
    if inputs.shape != (60, 22) or not np.isfinite(inputs).all():
        return 0.0
    models, metadata = _load_frozen(path)
    torch.set_num_threads(1)
    tensor = torch.from_numpy(inputs).unsqueeze(0)
    with torch.inference_mode():
        predictions = np.asarray([float(model(tensor).item()) for model in models], dtype=np.float64)
    value = float(predictions.mean() / metadata["target_multiplier"])
    return value if np.isfinite(value) else 0.0


def load_frozen_baselines(path):
    """Read B1 coefficients and the fitting mean from numeric/string NPZ arrays."""
    _assert_feature_contract()
    path = Path(path)
    if path.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise ValueError("Frozen baseline file is too large")
    expected = {"coef", "intercept", "signed_mean", "alpha", "columns", "feature_version", "scale_version", "train_start", "train_end", "n_train"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected:
            raise ValueError("Frozen baseline keys differ from the declared schema")
        values = {key: archive[key].copy() for key in archive.files}
    if values["coef"].shape != (10,) or values["coef"].dtype.kind != "f" or not np.isfinite(values["coef"]).all():
        raise ValueError("B1 requires ten finite coefficients")
    for key in ["intercept", "signed_mean", "alpha"]:
        if values[key].shape != () or values[key].dtype.kind not in "fi" or not np.isfinite(values[key]).item():
            raise ValueError(f"Invalid frozen baseline scalar: {key}")
    if (values["columns"].shape != (10,) or values["columns"].dtype.kind not in "US"
            or tuple(values["columns"].tolist()) != B1_COLUMNS):
        raise ValueError("B1 column names/order do not match")
    for key, expected_value in dict(feature_version="F002", scale_version="S1b", train_start="2005-04-28", train_end="2023-09-06").items():
        if values[key].shape != () or values[key].dtype.kind not in "US" or values[key].item() != expected_value:
            raise ValueError(f"Frozen baseline metadata mismatch: {key}")
    if (values["alpha"].item() != 10000.0 or values["n_train"].shape != ()
            or values["n_train"].dtype.kind not in "iu" or values["n_train"].item() != 4621):
        raise ValueError("Frozen baseline fitting configuration differs")
    return dict(coef=values["coef"], intercept=float(values["intercept"]), signed_mean=float(values["signed_mean"]),
                alpha=float(values["alpha"]), columns=B1_COLUMNS, feature_version="F002", scale_version="S1b",
                train_start="2005-04-28", train_end="2023-09-06", n_train=4621)


def predict_frozen_baselines(history, path=None):
    """Return aligned B1, zero and frozen-mean forecasts without refitting."""
    from final_model import compute_ridge_inputs
    path, key = _path_and_key(path, FINAL_BASELINE_FILENAME)
    if _FROZEN_BASELINE_CACHE["key"] != key:
        _FROZEN_BASELINE_CACHE.update(key=key, parameters=load_frozen_baselines(path))
    parameters = _FROZEN_BASELINE_CACHE["parameters"]
    bounded = _bounded_history(history)
    b1 = 0.0
    if bounded is not None:
        row = compute_ridge_inputs({"AAPL": bounded}, scale_version="S1b")["B1"].iloc[-1].to_numpy(dtype=np.float64)
        if row.shape == (10,) and np.isfinite(row).all():
            prediction = float(row @ parameters["coef"] + parameters["intercept"])
            if np.isfinite(prediction):
                b1 = prediction
    return {"zero": 0.0, "B1": b1, "mean": parameters["signed_mean"]}


def predict_b1_next(history, path=None):
    return predict_frozen_baselines(history, path)["B1"]
