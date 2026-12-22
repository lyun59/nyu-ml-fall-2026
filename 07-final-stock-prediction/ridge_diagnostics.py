"""Approved Phase 1b development diagnostics; no filesystem or 2024 access.

The caller supplies already prepared F002/S1b inputs and the approved folds.
Hyperparameters are selected before scoring the current fold. Returned audit
tables retain every fit, candidate loss, selected prediction and coefficient.
"""
import hashlib

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from final_model import EFFECTIVE_LOOKBACK, FEATURE_VERSION, RIDGE_HEAD_COLUMNS, RIDGE_HEAD_TARGETS


ALPHA_GRID = (1.0, 100.0, 10000.0)
FIRST_ALPHA = 100.0
BLOCK_LENGTH = 20
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_SEED = 0
ALPHA_GROUPS = (
    ("B1",), ("M_P", "M_PV"), ("M_V",), ("M_R", "M_RV"),
    ("M_V_range",), ("M_R_range", "M_RV_range"),
)
COMPARISON_SPECS = (
    ("H1_price", "simple_return", "M_PV", "M_P"),
    ("H1_zero", "simple_return", "M_PV", "zero"),
    ("B1_zero", "simple_return", "B1", "zero"),
    ("H2a_abs", "absolute_return", "M_V", "constant"),
    ("H2b_abs", "absolute_return", "M_RV", "M_R"),
    ("H2a_range", "log_range", "M_V_range", "constant"),
    ("H2b_range", "log_range", "M_RV_range", "M_R_range"),
)


def select_alpha_from_history(candidates, group, train_end, current_fold):
    """Select by historical paired loss, excluding current-fold and gap labels."""
    if current_fold == 1:
        return dict(alpha=FIRST_ALPHA, tuning_n=0, max_tuning_date=pd.NaT,
                    scores=pd.DataFrame(columns=["alpha", "mean_loss", "n"]))
    cutoff = pd.Timestamp(train_end)
    eligible = candidates.loc[
        candidates["fold"].lt(current_fold)
        & pd.to_datetime(candidates["target_date"]).le(cutoff)
        & candidates["head"].isin(group)
    ].copy()
    if eligible.empty:
        raise ValueError("No eligible earlier-fold losses for alpha selection")
    key = ["fold", "row_id", "target_date"]
    score_rows, reference_keys = [], None
    for alpha in ALPHA_GRID:
        subset = eligible.loc[eligible["alpha"].eq(alpha)]
        if subset.duplicated(key + ["head"]).any():
            raise ValueError("Duplicate candidate losses")
        paired = subset.pivot(index=key, columns="head", values="loss")
        if set(paired.columns) != set(group) or paired.isna().any().any():
            raise ValueError("Compared models need identical historical tuning dates")
        paired = paired.loc[:, list(group)].sort_index()
        if reference_keys is None:
            reference_keys = paired.index
        elif not paired.index.equals(reference_keys):
            raise ValueError("Alpha candidates need identical tuning dates")
        if not np.isfinite(paired.to_numpy()).all():
            raise ValueError("Non-finite tuning loss")
        score_rows.append(dict(alpha=alpha, mean_loss=float(paired.mean(axis=1).mean()), n=len(paired)))
    scores = pd.DataFrame(score_rows)
    chosen = scores.sort_values(["mean_loss", "alpha"], ascending=[True, False]).iloc[0]
    return dict(alpha=float(chosen["alpha"]), tuning_n=int(chosen["n"]),
                max_tuning_date=pd.Timestamp(eligible["target_date"].max()), scores=scores)


def make_bootstrap_indices(frame, repetitions=BOOTSTRAP_REPETITIONS,
                           block_length=BLOCK_LENGTH, seed=BOOTSTRAP_SEED):
    """Moving blocks within folds/contiguous target runs, retaining run sizes.

    row_id refers to the original unscreened target-row position, so a missing
    target leaves a hole rather than making its neighbors adjacent. Short runs
    are retained whole and explicitly flagged, as specified before fitting.
    """
    if len(frame) == 0 or repetitions < 1 or block_length < 1:
        raise ValueError("Nonempty rows and positive bootstrap settings required")
    dates = pd.to_datetime(frame["target_date"])
    if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("Bootstrap dates must be ordered and unique")
    fold = frame["fold"].to_numpy()
    row_id = frame["row_id"].to_numpy(dtype=int)
    breaks = np.r_[0, np.flatnonzero((fold[1:] != fold[:-1]) | (np.diff(row_id) != 1)) + 1, len(frame)]
    rng = np.random.default_rng(seed)
    samples, short_segments = [], 0
    for start, stop in zip(breaks[:-1], breaks[1:]):
        n = int(stop - start)
        if n < block_length:
            samples.append(np.tile(np.arange(start, stop), (repetitions, 1)))
            short_segments += 1
        else:
            blocks = (n + block_length - 1) // block_length
            starts = rng.integers(0, n - block_length + 1, size=(repetitions, blocks))
            indices = (starts[:, :, None] + np.arange(block_length)).reshape(repetitions, -1)[:, :n]
            samples.append(indices + start)
    return np.concatenate(samples, axis=1), dict(short_segments=short_segments, n_segments=len(samples))


def _comparison_losses(predictions, baseline_records):
    tables = []
    keys = ["fold", "row_id", "target_date"]
    for comparison, target, candidate, baseline in COMPARISON_SPECS:
        selected = predictions.loc[predictions["head"].eq(candidate), keys + ["target", "y", "pred"]].copy()
        selected = selected.sort_values("target_date").reset_index(drop=True)
        if selected.empty or selected.duplicated(keys).any() or not selected["target"].eq(target).all():
            raise ValueError("Invalid candidate prediction dates/target")
        if baseline == "zero":
            selected["baseline_pred"] = 0.0
        elif baseline == "constant":
            means = baseline_records.loc[baseline_records["target"].eq(target), ["fold", "constant"]]
            selected = selected.merge(means, on="fold", how="left", validate="many_to_one")
            selected = selected.rename(columns={"constant": "baseline_pred"})
        else:
            peer = predictions.loc[predictions["head"].eq(baseline), keys + ["y", "pred"]]
            if len(peer) != len(selected):
                raise ValueError("Baseline/candidate date count differs")
            selected = selected.merge(peer, on=keys, how="left", validate="one_to_one", suffixes=("", "_baseline"))
            if not np.array_equal(selected["y"].to_numpy(), selected["y_baseline"].to_numpy()):
                raise ValueError("Baseline/candidate target mismatch")
            selected = selected.rename(columns={"pred_baseline": "baseline_pred"}).drop(columns="y_baseline")
        if not np.isfinite(selected[["y", "pred", "baseline_pred"]].to_numpy()).all():
            raise ValueError("Non-finite included target or prediction")
        selected["loss_baseline"] = (selected["y"] - selected["baseline_pred"]) ** 2
        selected["loss_candidate"] = (selected["y"] - selected["pred"]) ** 2
        selected["difference"] = selected["loss_baseline"] - selected["loss_candidate"]
        selected["comparison"] = comparison
        selected["candidate"] = candidate
        selected["baseline"] = baseline
        tables.append(selected.sort_values("target_date").reset_index(drop=True))
    return pd.concat(tables, ignore_index=True)


def evaluate_comparisons(predictions, baseline_records, repetitions=BOOTSTRAP_REPETITIONS):
    """Paired validation MSE/gain and exploratory fold/pooled block intervals."""
    losses = _comparison_losses(predictions, baseline_records)
    output, manifests, cache = [], [], {}
    for comparison, target, candidate, baseline in COMPARISON_SPECS:
        daily = losses.loc[losses["comparison"].eq(comparison)].sort_values("target_date")
        slices = [(int(fold), daily.loc[daily["fold"].eq(fold)]) for fold in sorted(daily["fold"].unique())]
        slices.append(("pooled", daily))
        for fold, rows in slices:
            rows = rows.reset_index(drop=True)
            identity = rows[["fold", "row_id", "target_date"]]
            key = hashlib.sha256(pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()).hexdigest()
            if key not in cache:
                indices, info = make_bootstrap_indices(identity, repetitions=repetitions)
                digest = hashlib.sha256(indices.tobytes()).hexdigest()
                cache[key] = indices, info, digest
            indices, info, digest = cache[key]
            baseline_mse = float(rows["loss_baseline"].mean())
            candidate_mse = float(rows["loss_candidate"].mean())
            if baseline_mse <= 0:
                raise ValueError("Relative MSE gain requires a positive baseline MSE")
            differences = rows["difference"].to_numpy()
            low, high = np.percentile(differences[indices].mean(axis=1), [2.5, 97.5])
            output.append(dict(comparison=comparison, target=target, candidate=candidate,
                               baseline=baseline, fold=fold, n=len(rows),
                               mse_baseline=baseline_mse, mse_candidate=candidate_mse,
                               G_percent=100.0 * (baseline_mse - candidate_mse) / baseline_mse,
                               mean_loss_difference=float(differences.mean()),
                               ci_low=float(low), ci_high=float(high), ci_scope="exploratory",
                               units="log_range_squared" if target == "log_range" else "return_squared",
                               short_segments=info["short_segments"]))
            manifests.append(dict(comparison=comparison, fold=fold, n=len(rows),
                                  index_key=key, indices_hash=digest, repetitions=repetitions,
                                  block_length=BLOCK_LENGTH, seed=BOOTSTRAP_SEED, **info))
    return dict(comparisons=pd.DataFrame(output), comparison_losses=losses,
                bootstrap_manifest=pd.DataFrame(manifests))


def evaluate_criteria(comparisons):
    """Apply the approved thresholds literally; no threshold chosen from results."""
    pooled = comparisons.loc[comparisons["fold"].eq("pooled")].set_index("comparison")
    records = []

    def add(hypothesis, target, criterion, met, observed, threshold, interpretation):
        records.append(dict(hypothesis=hypothesis, target=target, criterion=criterion,
                            criterion_met=bool(met), observed=observed, threshold=threshold,
                            interpretation=interpretation, ci_scope="exploratory"))

    h1_price, h1_zero = pooled.loc["H1_price"], pooled.loc["H1_zero"]
    add("H1", "simple_return", "change_my_view", h1_price.ci_low > 0 and h1_zero.ci_low > 0,
        f"CI lows: price={h1_price.ci_low:.12g}, zero={h1_zero.ci_low:.12g}",
        "Both paired CI lower bounds > 0", "Reconsider weak directional information")
    add("H1", "simple_return", "meaningful_improvement", h1_price.G_percent >= 0.1,
        float(h1_price.G_percent), "G versus M_P >= 0.1%", "Incremental effect size; zero comparison is separate")
    for suffix, target in [("abs", "absolute_return"), ("range", "log_range")]:
        label = "" if suffix == "abs" else "_range"
        h2a_id, h2b_id = "H2a_" + suffix, "H2b_" + suffix
        h2a, h2b = pooled.loc[h2a_id], pooled.loc[h2b_id]
        fold_rows = comparisons.loc[comparisons["comparison"].eq(h2a_id) & ~comparisons["fold"].eq("pooled")]
        if len(fold_rows) != 4:
            raise ValueError("Approved fold-stability criterion requires all four folds")
        nonpositive = int(fold_rows["G_percent"].le(0).sum())
        add("H2a" + label, target, "change_my_view", nonpositive >= 3, nonpositive,
            "At least 3 of 4 fold gains <= 0", "Weaken standalone-benefit expectation (not a support criterion)")
        add("H2a" + label, target, "meaningful_improvement", h2a.G_percent >= 1.0,
            float(h2a.G_percent), "G versus target-specific constant >= 1.0%", "Standalone effect size")
        add("H2b" + label, target, "change_my_view", h2b.ci_low > 0, float(h2b.ci_low),
            "Paired CI lower bound > 0", "Support incremental predictive information")
        add("H2b" + label, target, "meaningful_improvement", h2b.G_percent >= 0.5,
            float(h2b.G_percent), "G versus M_R >= 0.5%", "Incremental effect size")
    result = pd.DataFrame(records)
    result["criterion_met"] = result["criterion_met"].astype(bool)
    return result


def _validate_inputs(data, folds):
    if data.get("scale_version") != "S1b":
        raise ValueError("Only the approved S1b design may be fitted")
    if data.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Unexpected raw feature version")
    dates = pd.to_datetime(data["dates"]["target_date"])
    inputs = pd.to_datetime(data["dates"]["input_date"])
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Target dates must be valid, ordered and unique")
    if (dates >= pd.Timestamp("2024-01-01")).any() or not (inputs < dates).all():
        raise ValueError("2024 access or invalid input/target alignment")
    if list(data["X"]) != list(RIDGE_HEAD_COLUMNS):
        raise ValueError("Unexpected Ridge heads")
    for head, columns in RIDGE_HEAD_COLUMNS.items():
        x = data["X"][head]
        if len(x) != len(dates) or list(x.columns) != list(columns) or not np.isfinite(x.to_numpy()).all():
            raise ValueError("Incorrect or non-finite Ridge design")
    targets = data["targets"]
    if len(targets) != len(dates) or not np.array_equal(data["target_valid"].to_numpy(), np.isfinite(targets.to_numpy())):
        raise ValueError("Target validity mismatch")
    folds = folds.copy().sort_values("fold").reset_index(drop=True)
    if list(folds["fold"]) != [1, 2, 3, 4]:
        raise ValueError("Exactly the approved four development folds are required")
    for column in ("train_start", "train_end", "validation_start", "validation_end"):
        folds[column] = pd.to_datetime(folds[column])
    prior_validation_end = None
    for row in folds.itertuples(index=False):
        if not (row.train_start <= row.train_end < row.validation_start <= row.validation_end < pd.Timestamp("2024-01-01")):
            raise ValueError("Invalid chronological split")
        if prior_validation_end is not None and prior_validation_end >= row.validation_start:
            raise ValueError("Validation folds overlap")
        if int(((dates > row.train_end) & (dates < row.validation_start)).sum()) < EFFECTIVE_LOOKBACK:
            raise ValueError("Train/validation gap is shorter than the approved lookback")
        prior_validation_end = row.validation_end
    return dates, folds


def run_ridge_diagnostics(data, folds):
    """Execute exactly 90 P1 fits and their prespecified development evaluation."""
    dates, folds = _validate_inputs(data, folds)
    candidates, selected_predictions = [], []
    fit_rows, selection_rows, coefficient_rows, baseline_rows, tuning_rows = [], [], [], [], []
    n = len(dates)
    row_ids = np.arange(n)
    with threadpool_limits(limits=1):
        for split in folds.itertuples(index=False):
            fold = int(split.fold)
            train_window = dates.between(split.train_start, split.train_end).to_numpy()
            validation_window = dates.between(split.validation_start, split.validation_end).to_numpy()
            past = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame()
            chosen = {}
            for group in ALPHA_GROUPS:
                decision = select_alpha_from_history(past, group, split.train_end, fold)
                for head in group:
                    chosen[head] = decision["alpha"]
                    selection_rows.append(dict(fold=fold, head=head, chosen_alpha=decision["alpha"],
                                               selection_group="+".join(group), tuning_n=decision["tuning_n"],
                                               max_tuning_date=decision["max_tuning_date"],
                                               train_end=split.train_end, selection_frozen_before=split.validation_start))
                for score in decision["scores"].to_dict("records"):
                    tuning_rows.append(dict(fold=fold, selection_group="+".join(group),
                                            train_end=split.train_end, **score))
            for target in ("absolute_return", "log_range"):
                y = data["targets"][target].to_numpy(dtype=float)
                train = train_window & data["target_valid"][target].to_numpy(dtype=bool)
                if not train.any():
                    raise ValueError("No valid fitting target for past-mean baseline")
                baseline_rows.append(dict(fold=fold, target=target, constant=float(y[train].mean()),
                                          n_train=int(train.sum()), train_start=split.train_start, train_end=split.train_end))
            for head, columns in RIDGE_HEAD_COLUMNS.items():
                target = RIDGE_HEAD_TARGETS[head]
                y = data["targets"][target].to_numpy(dtype=float)
                valid = data["target_valid"][target].to_numpy(dtype=bool)
                train, validation = train_window & valid, validation_window & valid
                if int(train.sum()) < 2 or not validation.any():
                    raise ValueError("Insufficient fitting or validation observations")
                x = data["X"][head].to_numpy(dtype=np.float64)
                alphas = ALPHA_GRID if fold < 4 else (chosen[head],)
                for alpha in alphas:
                    model = Ridge(alpha=alpha, solver="svd", fit_intercept=True)
                    model.fit(x[train], y[train])
                    prediction = np.asarray(model.predict(x[validation]), dtype=float)
                    if not np.isfinite(prediction).all():
                        raise ValueError("Non-finite Ridge prediction")
                    keep = alpha == chosen[head]
                    fit_id = f"S1b_{head}_F{fold}_a{alpha:g}"
                    losses = (y[validation] - prediction) ** 2
                    table = pd.DataFrame(dict(fit_id=fit_id, head=head, target=target, fold=fold,
                                              alpha=alpha, row_id=row_ids[validation], target_date=dates.loc[validation].to_numpy(),
                                              y=y[validation], pred=prediction, loss=losses))
                    candidates.append(table)
                    if keep:
                        selected_predictions.append(table.copy())
                    fit_rows.append(dict(fit_id=fit_id, head=head, target=target, fold=fold, alpha=alpha,
                                         n_train=int(train.sum()), n_validation=int(validation.sum()),
                                         n_params=len(columns) + 1, selected=bool(keep),
                                         train_start=split.train_start, train_end=split.train_end,
                                         validation_start=split.validation_start, validation_end=split.validation_end,
                                         validation_mse=float(losses.mean()), feature_version=FEATURE_VERSION, scale_version="S1b"))
                    for term, value in zip(tuple(columns) + ("intercept",), np.r_[model.coef_, model.intercept_]):
                        coefficient_rows.append(dict(fit_id=fit_id, head=head, target=target, fold=fold,
                                                     alpha=alpha, term=term, coefficient=float(value), selected=bool(keep)))
    fits = pd.DataFrame(fit_rows)
    selections = pd.DataFrame(selection_rows)
    predictions = pd.concat(selected_predictions, ignore_index=True)
    baseline_records = pd.DataFrame(baseline_rows)
    assert len(fits) == 90 and len(selections) == 36
    assert len(fits[["head", "alpha"]].drop_duplicates()) == 27
    assert int(fits["selected"].sum()) == 36
    evaluation = evaluate_comparisons(predictions, baseline_records)
    return dict(fits=fits, selections=selections, predictions=predictions,
                candidates=pd.concat(candidates, ignore_index=True), coefficients=pd.DataFrame(coefficient_rows),
                baseline_records=baseline_records, tuning_scores=pd.DataFrame(tuning_rows),
                criteria=evaluate_criteria(evaluation["comparisons"]), **evaluation,
                metadata=dict(fit_count=90, configuration_count=27, selected_prediction_sets=36,
                              baseline_estimates=8, zero_baseline=0.0, feature_version=FEATURE_VERSION,
                              scale_version="S1b", sklearn_version=sklearn.__version__, solver="svd",
                              alpha_grid=list(ALPHA_GRID), fold1_alpha=FIRST_ALPHA,
                              bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repetitions=BOOTSTRAP_REPETITIONS,
                              block_length=BLOCK_LENGTH, ci_scope="exploratory", device="CPU", blas_threads=1))
