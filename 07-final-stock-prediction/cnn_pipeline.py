"""Frozen capacity-matched CNN protocol: supplied data only, chronological inner selection.

Market files are never opened here. A caller supplies AAPL history and the
already approved B1 fitting/validation manifest. Optional output files are
audit snapshots, not a cache that silently skips or repeats optimizer runs.

This independent runner preserves L001 training logic. Its architecture-only
source parity is checked against lstm_pipeline.py; no earlier runner globals are rebound.
The 63-step nominal receptive field receives only the supplied 60 feature rows;
left padding is zero, so it adds no data dependency or gap requirement.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from final_model import (
    FEATURE_VERSION, RIDGE_SCALE_VERSION, RIDGE_HEAD_COLUMNS,
    NN_WINDOW, EFFECTIVE_LOOKBACK, compute_gru_inputs,
)
from cnn_model import CausalCNNReturnModel


EXPERIMENT_VERSION = "C001"
VARIANTS = ("full", "without_continuous_volume")
SEEDS = (0, 1, 2)
INPUT_COLUMNS = tuple(RIDGE_HEAD_COLUMNS["M_PV"])
VOLUME_COLUMNS = ("relative_volume", "volume_return_interaction")
TARGET_MULTIPLIER = 100.0
CONFIG = {
    "experiment_version": EXPERIMENT_VERSION,
    "feature_version": FEATURE_VERSION,
    "scale_version": RIDGE_SCALE_VERSION,
    "input_columns": list(INPUT_COLUMNS),
    "window": 60,
    "lookback": 80,
    "input_size": 22,
    "channels": 10,
    "kernel_size": 3,
    "dilations": [1, 2, 4, 8, 16],
    "receptive_field": 63,
    "padding": "left_zero",
    "activation": "ReLU",
    "layers": 5,
    "dropout": 0.1,
    "target_multiplier": TARGET_MULTIPLIER,
    "variants": list(VARIANTS),
    "seeds": list(SEEDS),
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "bias_weight_decay": 0.0,
    "batch_size": 64,
    "gradient_clip": 1.0,
    "inner_validation_rows": 252,
    "inner_gap_rows": 80,
    "max_inner_epochs": 30,
    "patience": 5,
    "minimum_improvement": 0.0,
    "epoch_selection": "earliest minimum mean inner MSE across both variants and all three seeds",
    "initial_head": "zero weights; bias = 100 times current fitting-label mean",
    "cpu_threads": 1,
    "parameter_count": 1921,
}
CONFIG_JSON = json.dumps(CONFIG, sort_keys=True, separators=(",", ":"))
CONFIG_SHA256 = hashlib.sha256(CONFIG_JSON.encode()).hexdigest()


def planned_fit_count(n_folds=4):
    """One inner run and one fresh full-fit run per variant/seed/fold."""
    return int(n_folds) * len(VARIANTS) * len(SEEDS) * 2


def prepare_cnn_data(history):
    """Align 60 past feature rows with a valid next-row signed return.

    The first eligible target is raw row80, including the prior20-row feature
    context. row_id=t-1 deliberately matches the saved Ridge target alignment.
    Invalid targets are omitted without renumbering original row identities.
    """
    raw = history.get("AAPL", pd.DataFrame()).reset_index(drop=True)
    if "Dt" not in raw:
        raise ValueError("AAPL dates are required for supervised CNN preparation")
    dates = pd.to_datetime(raw["Dt"], errors="raise")
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("AAPL dates must be finite, sorted and unique")
    if dates.ge("2024-01-01").any():
        raise ValueError("This development pipeline must not contain 2024 or later targets")
    features = compute_gru_inputs({"AAPL": raw}, variant="full")
    if tuple(features.columns) != INPUT_COLUMNS:
        raise ValueError("The first CNN uses the approved 22 M_PV feature columns")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Prepared feature values must be finite")

    def numeric(name):
        source = raw[name] if name in raw else pd.Series(np.nan, index=raw.index)
        return pd.to_numeric(source, errors="coerce").astype(float)

    close, factor, dividend = (numeric(name) for name in ("Close", "Factor", "Div"))
    previous = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        labels = (close * factor + dividend) / previous - 1.0
    valid = ((close > 0) & (previous > 0) & (factor > 0)
             & np.isfinite(close) & np.isfinite(previous) & np.isfinite(factor)
             & np.isfinite(dividend) & np.isfinite(labels))
    target_rows = np.flatnonzero(valid.to_numpy() & (np.arange(len(raw)) >= EFFECTIVE_LOOKBACK))
    values = features.to_numpy(dtype=np.float32)
    if len(target_rows):
        X = np.stack([values[t - NN_WINDOW:t] for t in target_rows]).astype(np.float32)
    else:
        X = np.empty((0, NN_WINDOW, len(INPUT_COLUMNS)), dtype=np.float32)
    aligned = pd.DataFrame({
        "row_id": target_rows - 1,
        "input_date": dates.iloc[target_rows - 1].to_numpy(),
        "target_date": dates.iloc[target_rows].to_numpy(),
    })
    return {
        "feature_version": FEATURE_VERSION,
        "scale_version": RIDGE_SCALE_VERSION,
        "columns": INPUT_COLUMNS,
        "window": NN_WINDOW,
        "lookback": EFFECTIVE_LOOKBACK,
        "X": X,
        "y": labels.iloc[target_rows].to_numpy(dtype=np.float64),
        "dates": aligned,
    }


def make_inner_split(fitting_rows, dates, validation_rows=252, gap_rows=80):
    """Split the approved fitting period, leaving its last252 targets untouched.

    Gap size is measured in original trading rows, not in a compacted valid-label
    index. Missing-label holes therefore cannot shrink the requested gap.
    """
    fitting_rows = np.asarray(fitting_rows, dtype=int)
    if len(fitting_rows) <= validation_rows + gap_rows:
        raise ValueError("Not enough fitting targets for inner training, gap and validation")
    selected = dates.iloc[fitting_rows]
    if not selected.target_date.is_monotonic_increasing or not selected.row_id.is_monotonic_increasing:
        raise ValueError("Fitting rows must be chronological")
    inner_validation = fitting_rows[-validation_rows:]
    first_validation_id = int(dates.iloc[inner_validation[0]].row_id)
    inner_training = fitting_rows[selected.row_id.to_numpy() < first_validation_id - gap_rows]
    gap = fitting_rows[(selected.row_id.to_numpy() >= first_validation_id - gap_rows)
                       & (selected.row_id.to_numpy() < first_validation_id)]
    if not len(inner_training):
        raise ValueError("The inner fitting segment is empty")
    train_last = dates.iloc[inner_training[-1]]
    val_first = dates.iloc[inner_validation[0]]
    if not train_last.target_date < val_first.target_date:
        raise ValueError("Inner fitting and validation dates overlap")
    if int(val_first.row_id) - int(train_last.row_id) - 1 < gap_rows:
        raise ValueError("Inner gap is shorter than the 80-row dependency")
    if np.intersect1d(inner_training, inner_validation).size:
        raise ValueError("Inner fitting and validation rows overlap")
    return inner_training, gap, inner_validation


def select_shared_epoch(joint_losses):
    """Select a trained epoch, resolving exact ties to the earliest epoch."""
    values = np.asarray(joint_losses, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite inner losses for at least one trained epoch are required")
    return int(np.argmin(values)) + 1


def _variant_array(X, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown CNN input variant")
    result = np.array(X, dtype=np.float32, copy=True)
    if variant == "without_continuous_volume":
        result[:, :, [INPUT_COLUMNS.index(name) for name in VOLUME_COLUMNS]] = 0.0
    return result


def _model_and_optimizer(seed, training_mean):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CausalCNNReturnModel(input_size=22, channels=10, kernel_size=3,
                                dilations=(1, 2, 4, 8, 16), dropout=0.1,
                                initial_mean=float(training_mean)).cpu()
    if sum(parameter.numel() for parameter in model.parameters()) != CONFIG["parameter_count"]:
        raise ValueError("Unexpected CNN parameter count")
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (biases if "bias" in name else weights).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": weights, "weight_decay": CONFIG["weight_decay"]},
        {"params": biases, "weight_decay": 0.0},
    ], lr=CONFIG["learning_rate"])
    return model, optimizer


def _train_epoch(model, optimizer, X, y, *, seed, epoch):
    """Identical epoch seeds match shuffles and dropout between paired variants."""
    model.train()
    epoch_seed = int(seed + 100_003 * epoch)
    torch.manual_seed(epoch_seed)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(epoch_seed))
    total = 0.0
    for start in range(0, len(y), CONFIG["batch_size"]):
        rows = order[start:start + CONFIG["batch_size"]]
        optimizer.zero_grad(set_to_none=True)
        prediction = model(X[rows])
        loss = torch.mean((prediction - y[rows]) ** 2)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite CNN training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite CNN gradient norm")
        optimizer.step()
        total += float(loss.detach()) * len(rows)
    return total / len(y) / TARGET_MULTIPLIER ** 2


def _predict(model, X):
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(X), 256):
            pieces.append(model(X[start:start + 256]).cpu().numpy().astype(np.float64)
                          / TARGET_MULTIPLIER)
    result = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite CNN prediction")
    return result


def _manifest(fold_manifest):
    source = fold_manifest.copy()
    if "head" in source:
        source = source.loc[source["head"].eq("B1")]
    columns = ["fold", "train_start", "train_end", "n_train", "validation_start", "validation_end"]
    if not set(columns).issubset(source.columns):
        raise ValueError("The approved B1 fitting manifest is required")
    source = source[columns].drop_duplicates().sort_values("fold").reset_index(drop=True)
    if source.fold.duplicated().any() or source.empty:
        raise ValueError("Each fold needs one unambiguous manifest row")
    for name in ("train_start", "train_end", "validation_start", "validation_end"):
        source[name] = pd.to_datetime(source[name], errors="raise")
        if source[name].isna().any() or source[name].ge("2024-01-01").any():
            raise ValueError("Only valid pre-2024 development manifest dates are permitted")
    if not ((source.train_start <= source.train_end)
            & (source.train_end < source.validation_start)
            & (source.validation_start <= source.validation_end)).all():
        raise ValueError("Manifest fitting/validation dates must be chronological and nonoverlapping")
    return source


def _validate_data(data):
    if (data.get("feature_version") != FEATURE_VERSION or data.get("scale_version") != RIDGE_SCALE_VERSION
            or tuple(data.get("columns", ())) != INPUT_COLUMNS
            or data.get("window") != 60 or data.get("lookback") != 80):
        raise ValueError("CNN data must preserve the frozen F002/S1b/60x22/80-row provenance")
    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.float64)
    dates = data["dates"].copy().reset_index(drop=True)
    if X.shape != (len(y), 60, 22) or len(dates) != len(y) or not len(y):
        raise ValueError("CNN examples, labels and dates must be nonempty and aligned")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Included CNN examples and targets must be finite")
    for name in ("target_date", "input_date"):
        dates[name] = pd.to_datetime(dates[name], errors="raise")
        if dates[name].isna().any() or dates[name].ge("2024-01-01").any():
            raise ValueError("Only pre-2024 development examples are permitted")
    if (not dates.target_date.is_unique or not dates.target_date.is_monotonic_increasing
            or not dates.row_id.is_unique or not dates.row_id.is_monotonic_increasing
            or not (dates.input_date < dates.target_date).all()):
        raise ValueError("CNN dates and original row IDs must be chronological and unambiguous")
    return X, y, dates


def run_cnn_experiment(data, fold_manifest, *, out_dir=None, progress=None):
    """Run exactly the frozen paired inner-selection/refit experiment.

    Model selection sees only each inner holdout. Each final model is initialized
    anew and fitted on the entire approved fitting period before its outer-fold
    loss is calculated. Seed means, rather than the best
    seed, form the primary predictions. Optional snapshots make interrupted
    optimizer runs visible; this function never resumes or silently refits.
    """
    X, y, dates = _validate_data(data)
    folds = _manifest(fold_manifest)
    destination = Path(out_dir) if out_dir is not None else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / "fits.csv").exists():
            raise FileExistsError("Use a new result directory: an existing run must not be silently repeated")
        (destination / "config.json").write_text(json.dumps(CONFIG, indent=2, sort_keys=True) + "\n")
    fits, history, selection_history, selections = [], [], [], []
    predictions, ensemble_predictions, state_dicts = [], [], {}
    callback = progress if progress is not None else lambda message: None
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def snapshot():
        if destination is None:
            return
        for name, records in (("fits", fits), ("history", history),
                              ("selection_history", selection_history), ("selections", selections)):
            if records:
                temporary = destination / f".{name}.csv.tmp"
                pd.DataFrame(records).to_csv(temporary, index=False)
                temporary.replace(destination / f"{name}.csv")

    def fit_record(fold, phase, variant, seed, rows, epochs):
        record = dict(
            fit_id=f"{EXPERIMENT_VERSION}_F{fold}_{phase}_{variant}_S{seed}",
            fold=int(fold), phase=phase, variant=variant, seed=int(seed),
            n_train=len(rows), n_params=CONFIG["parameter_count"],
            train_start=dates.iloc[rows[0]].target_date,
            train_end=dates.iloc[rows[-1]].target_date,
            training_mean=float(y[rows].mean()), max_epochs=int(epochs),
            epochs_completed=0, selected_epoch=np.nan, status="running",
            feature_version=FEATURE_VERSION, scale_version=RIDGE_SCALE_VERSION,
            config_sha256=CONFIG_SHA256,
        )
        fits.append(record)
        snapshot()
        return record

    try:
        for fold in folds.itertuples(index=False):
            fitting = np.flatnonzero(dates.target_date.between(fold.train_start, fold.train_end).to_numpy())
            outer = np.flatnonzero(dates.target_date.between(fold.validation_start, fold.validation_end).to_numpy())
            if len(fitting) != int(fold.n_train) or not len(outer):
                raise ValueError("Prepared target counts do not match the B1 fitting manifest")
            if (dates.iloc[fitting[0]].target_date != fold.train_start
                    or dates.iloc[fitting[-1]].target_date != fold.train_end
                    or dates.iloc[outer[0]].target_date != fold.validation_start
                    or dates.iloc[outer[-1]].target_date != fold.validation_end):
                raise ValueError("Prepared targets do not match exact manifest endpoints")
            if int(dates.iloc[outer[0]].row_id) - int(dates.iloc[fitting[-1]].row_id) - 1 < 80:
                raise ValueError("The outer gap is shorter than the approved 80-row lookback")
            inner_train, inner_gap, inner_val = make_inner_split(fitting, dates)
            inner_y = torch.from_numpy((y[inner_train] * TARGET_MULTIPLIER).astype(np.float32))
            by_variant = {
                variant: (
                    torch.from_numpy(_variant_array(X[inner_train], variant)),
                    torch.from_numpy(_variant_array(X[inner_val], variant)),
                ) for variant in VARIANTS
            }
            inner_models = []
            for variant in VARIANTS:
                for seed in SEEDS:
                    model, optimizer = _model_and_optimizer(seed, float(y[inner_train].mean()))
                    record = fit_record(fold.fold, "inner", variant, seed, inner_train, 30)
                    inner_models.append((variant, seed, model, optimizer, record))
            joint_losses, best_loss, failures = [], float("inf"), 0
            for epoch in range(1, CONFIG["max_inner_epochs"] + 1):
                losses = []
                for variant, seed, model, optimizer, record in inner_models:
                    train_X, validation_X = by_variant[variant]
                    train_loss = _train_epoch(model, optimizer, train_X, inner_y, seed=seed, epoch=epoch)
                    inner_pred = _predict(model, validation_X)
                    validation_loss = float(np.mean((y[inner_val] - inner_pred) ** 2))
                    losses.append(validation_loss)
                    record["epochs_completed"] = epoch
                    history.append(dict(fit_id=record["fit_id"], fold=int(fold.fold), phase="inner",
                                        variant=variant, seed=seed, epoch=epoch,
                                        online_train_mse=train_loss, inner_validation_mse=validation_loss))
                    snapshot()
                joint = float(np.mean(losses))
                joint_losses.append(joint)
                selection_history.append(dict(fold=int(fold.fold), epoch=epoch,
                                              mean_inner_validation_mse=joint, n_models=len(losses)))
                if joint < best_loss:
                    best_loss, failures = joint, 0
                else:
                    failures += 1
                snapshot()
                callback(f"CNN fold {fold.fold} inner epoch {epoch}: joint MSE {joint:.9g}")
                if failures >= CONFIG["patience"]:
                    break
            selected_epoch = select_shared_epoch(joint_losses)
            for _, _, _, _, record in inner_models:
                record.update(status="complete", selected_epoch=selected_epoch)
            selections.append(dict(
                fold=int(fold.fold), selected_epoch=selected_epoch,
                inner_epochs_run=len(joint_losses), inner_best_mean_mse=float(joint_losses[selected_epoch - 1]),
                inner_train_n=len(inner_train), inner_gap_n=len(inner_gap), inner_validation_n=len(inner_val),
                inner_train_start=dates.iloc[inner_train[0]].target_date,
                inner_train_end=dates.iloc[inner_train[-1]].target_date,
                inner_validation_start=dates.iloc[inner_val[0]].target_date,
                inner_validation_end=dates.iloc[inner_val[-1]].target_date,
                selection_frozen_before=fold.validation_start,
                uses_outer_validation_labels=False,
            ))
            snapshot()
            callback(f"CNN fold {fold.fold}: frozen shared epoch {selected_epoch}; fresh full-period refits next")
            del inner_models, by_variant

            full_y = torch.from_numpy((y[fitting] * TARGET_MULTIPLIER).astype(np.float32))
            # Outer features can be prepared now; their outcomes are only scored after refitting.
            for variant in VARIANTS:
                fit_X = torch.from_numpy(_variant_array(X[fitting], variant))
                outer_X = torch.from_numpy(_variant_array(X[outer], variant))
                variant_predictions = []
                for seed in SEEDS:
                    model, optimizer = _model_and_optimizer(seed, float(y[fitting].mean()))
                    record = fit_record(fold.fold, "refit", variant, seed, fitting, selected_epoch)
                    record["selected_epoch"] = selected_epoch
                    for epoch in range(1, selected_epoch + 1):
                        train_loss = _train_epoch(model, optimizer, fit_X, full_y, seed=seed, epoch=epoch)
                        record["epochs_completed"] = epoch
                        history.append(dict(fit_id=record["fit_id"], fold=int(fold.fold), phase="refit",
                                            variant=variant, seed=seed, epoch=epoch,
                                            online_train_mse=train_loss, inner_validation_mse=np.nan))
                        snapshot()
                        callback(f"CNN fold {fold.fold} {variant} seed {seed}: refit epoch {epoch}/{selected_epoch}")
                    predicted = _predict(model, outer_X)
                    record.update(status="complete", validation_mse=float(np.mean((y[outer] - predicted) ** 2)),
                                  n_validation=len(outer), validation_start=fold.validation_start,
                                  validation_end=fold.validation_end)
                    frame = dates.iloc[outer].copy().reset_index(drop=True)
                    frame["fold"], frame["variant"], frame["seed"] = int(fold.fold), variant, seed
                    frame["head"], frame["target"] = f"CNN_{variant}", "simple_return"
                    frame["fit_id"], frame["y"], frame["pred"] = record["fit_id"], y[outer], predicted
                    frame["loss"] = (frame.y - frame.pred) ** 2
                    predictions.append(frame)
                    variant_predictions.append(predicted)
                    state_dicts[f"F{fold.fold}_{variant}_S{seed}"] = {
                        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                    }
                    snapshot()
                frame = dates.iloc[outer].copy().reset_index(drop=True)
                frame["fold"], frame["variant"] = int(fold.fold), variant
                frame["head"], frame["target"] = f"CNN_{variant}", "simple_return"
                frame["y"] = y[outer]
                frame["pred"] = np.mean(np.stack(variant_predictions), axis=0)
                frame["loss"] = (frame.y - frame.pred) ** 2
                frame["n_seeds"] = len(SEEDS)
                ensemble_predictions.append(frame)
            if destination is not None:
                pd.concat(predictions, ignore_index=True).to_csv(destination / "predictions.csv.gz", index=False)
                pd.concat(ensemble_predictions, ignore_index=True).to_csv(destination / "ensemble_predictions.csv.gz", index=False)
                torch.save(state_dicts, destination / "refit_state_dicts.pt")
            callback(f"CNN fold {fold.fold}: all six refits and both seed-mean prediction sets saved")
        result = dict(
            fits=pd.DataFrame(fits), history=pd.DataFrame(history),
            selection_history=pd.DataFrame(selection_history), selections=pd.DataFrame(selections),
            predictions=pd.concat(predictions, ignore_index=True),
            ensemble_predictions=pd.concat(ensemble_predictions, ignore_index=True),
            state_dicts=state_dicts,
            metadata=dict(status="complete", config=deepcopy(CONFIG), config_sha256=CONFIG_SHA256,
                          actual_network_fits=len(fits), planned_network_fits=planned_fit_count(len(folds)),
                          inner_network_fits=sum(row["phase"] == "inner" for row in fits),
                          refit_network_fits=sum(row["phase"] == "refit" for row in fits),
                          fitted_variant_seed_settings=len(VARIANTS) * len(SEEDS),
                          seeds=list(SEEDS), device="cpu", torch_version=torch.__version__,
                          target_units="raw signed simple return", final_model_selected=False,
                          test_year_accessed=False),
        )
        if len(fits) != planned_fit_count(len(folds)) or not result["fits"].status.eq("complete").all():
            raise AssertionError("Frozen CNN fit count/completion mismatch")
        if destination is not None:
            (destination / "metadata.json").write_text(json.dumps(result["metadata"], indent=2, sort_keys=True) + "\n")
        return result
    finally:
        snapshot()
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
