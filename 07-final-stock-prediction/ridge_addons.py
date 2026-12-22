"""Post-fit Phase 1b diagnostics using supplied, stored prediction tables only.

This module does not load market data, estimate a model, or select settings.
Training-period signed means, when authorized, must be provided by the caller.
All confidence intervals use the pre-approved paired, within-fold block scheme
and are exploratory development-period intervals.
"""

import hashlib

import numpy as np
import pandas as pd

from ridge_diagnostics import (
    ALPHA_GRID,
    BLOCK_LENGTH,
    BOOTSTRAP_REPETITIONS,
    BOOTSTRAP_SEED,
    evaluate_comparisons,
    evaluate_criteria,
    make_bootstrap_indices,
)


DATE_KEYS = ["fold", "row_id", "target_date"]
SIGNED_HEADS = ("B1", "M_P", "M_PV")
TAIL_SCOPE = "exploratory; conditional on excluding the global largest 1% realized absolute returns"
MEAN_SCOPE = "exploratory; additional frozen training-mean reference on all validation dates"


def _validated_predictions(predictions):
    required = ["head", "target", *DATE_KEYS, "y", "pred"]
    if not set(required).issubset(predictions.columns) or predictions.empty:
        raise ValueError("Nonempty stored predictions with head, target, dates, y and pred are required")
    result = predictions.copy()
    result["target_date"] = pd.to_datetime(result["target_date"], errors="raise")
    if result["target_date"].isna().any() or result["target_date"].ge("2024-01-01").any():
        raise ValueError("Only valid development dates before 2024 are permitted")
    if result.duplicated(["head", "target_date"]).any():
        raise ValueError("Each stored head must have one prediction per target date")
    if not np.isfinite(result[["y", "pred", "row_id", "fold"]].to_numpy(dtype=float)).all():
        raise ValueError("Stored targets, predictions and row identities must be finite")
    for column in ("row_id", "fold"):
        if not result[column].eq(result[column].astype(int)).all():
            raise ValueError("Fold and original row_id must be integers")
    return result


def _signed_reference(predictions):
    reference = predictions.loc[predictions["head"].eq("M_PV")].sort_values("target_date").reset_index(drop=True)
    if reference.empty or not reference["target"].eq("simple_return").all():
        raise ValueError("M_PV signed-return targets are required to identify validation dates")
    return reference


def _check_same_identity(frame, reference):
    left = frame.sort_values("target_date")[DATE_KEYS].reset_index(drop=True)
    right = reference.sort_values("target_date")[DATE_KEYS].reset_index(drop=True)
    if len(left) != len(right) or not np.array_equal(left.to_numpy(), right.to_numpy()):
        raise ValueError("Stored heads must share the same fold, original row_id and target dates")


def analyze_tail_sensitivity(predictions, baseline_records, tail_fraction=0.01,
                             repetitions=BOOTSTRAP_REPETITIONS):
    """Remove one global top-1% date set; do not rerank separately within folds.

    Dates tied on realized |signed return| are ordered chronologically. Every
    head, including range-target heads, loses exactly the same dates. Original
    row_id values are retained so bootstrap blocks cannot cross removed dates.
    The threshold and approved criteria remain unchanged; the trimmed sample
    is an ex-post sensitivity check, not an alternative primary evaluation.
    """
    if tail_fraction != 0.01:
        raise ValueError("The approved sensitivity analysis drops exactly the largest 1% of dates")
    stored = _validated_predictions(predictions)
    reference = _signed_reference(stored)
    for _, head in stored.groupby("head", sort=False):
        _check_same_identity(head, reference)
    n_drop = int(np.ceil(tail_fraction * len(reference)))
    if n_drop >= len(reference):
        raise ValueError("Tail sensitivity must retain validation dates")
    ranking = reference[DATE_KEYS + ["y"]].rename(columns={"y": "signed_return"})
    ranking["absolute_return"] = ranking["signed_return"].abs()
    dropped = ranking.sort_values(
        ["absolute_return", "target_date"], ascending=[False, True], kind="mergesort"
    ).head(n_drop).reset_index(drop=True)
    dropped.insert(0, "rank", np.arange(1, n_drop + 1))
    remove = set(dropped["target_date"])
    filtered = stored.loc[~stored["target_date"].isin(remove)].copy()
    # Do not replace original row_id with the filtered DataFrame index.
    counts = []
    for fold in sorted(reference["fold"].unique()):
        n_original = int(reference["fold"].eq(fold).sum())
        n_dropped = int(dropped["fold"].eq(fold).sum())
        counts.append(dict(fold=int(fold), n_original=n_original, n_dropped=n_dropped,
                           n_retained=n_original - n_dropped))
    counts.append(dict(fold="pooled", n_original=len(reference), n_dropped=n_drop,
                       n_retained=len(reference) - n_drop))
    evaluation = evaluate_comparisons(filtered, baseline_records, repetitions=repetitions)
    criteria = evaluate_criteria(evaluation["comparisons"])
    for table in (*evaluation.values(), criteria):
        table["analysis_scope"] = TAIL_SCOPE
    return dict(dropped_dates=dropped, date_counts=pd.DataFrame(counts),
                filtered_predictions=filtered, criteria=criteria, **evaluation)


def audit_prediction_spread(predictions, selections, coefficients):
    """Describe prediction variation and grid boundaries without fitting.

    A boundary alpha or small prediction spread alone does not establish that
    slope coefficients are inactive. The saved intercept is reported separately
    from the prediction mean; these quantities need not equal the fitting mean.
    Standard deviations use ddof=0 throughout.
    """
    stored = _validated_predictions(predictions)
    selected = coefficients.copy()
    if "selected" in selected:
        flags = selected["selected"].astype(str).str.lower()
        if not flags.isin(["true", "false", "1", "0"]).all():
            raise ValueError("Coefficient selection flags must be Boolean")
        selected = selected.loc[flags.isin(["true", "1"])]
    output = []
    for head in SIGNED_HEADS:
        rows = stored.loc[stored["head"].eq(head)]
        if rows.empty or not rows["target"].eq("simple_return").all():
            raise ValueError("All three signed-return heads are required")
        for fold, daily in rows.groupby("fold", sort=True):
            choice = selections.loc[selections["head"].eq(head) & selections["fold"].eq(fold)]
            if len(choice) != 1:
                raise ValueError("Each signed head/fold must have one alpha selection")
            alpha = float(choice.iloc[0]["chosen_alpha"])
            if "alpha" in daily and not daily["alpha"].eq(alpha).all():
                raise ValueError("Prediction alpha differs from its saved selection")
            intercepts = selected.loc[
                selected["head"].eq(head) & selected["fold"].eq(fold)
                & selected["alpha"].eq(alpha) & selected["term"].eq("intercept")
            ]
            if len(intercepts) != 1 or not np.isfinite(intercepts.iloc[0]["coefficient"]):
                raise ValueError("Exactly one finite saved selected intercept is required")
            if "fit_id" in daily and "fit_id" in intercepts:
                if not daily["fit_id"].eq(intercepts.iloc[0]["fit_id"]).all():
                    raise ValueError("Saved intercept and predictions come from different fits")
            intercept = float(intercepts.iloc[0]["coefficient"])
            predicted = daily["pred"].to_numpy(dtype=float)
            residual = predicted - intercept
            output.append(dict(
                head=head, fold=int(fold), n=len(daily), chosen_alpha=alpha,
                at_grid_max=bool(alpha == max(ALPHA_GRID)),
                prediction_mean=float(predicted.mean()), prediction_std=float(predicted.std(ddof=0)),
                realized_return_std=float(daily["y"].to_numpy(dtype=float).std(ddof=0)),
                saved_intercept=intercept, prediction_minus_intercept_mean=float(residual.mean()),
                prediction_minus_intercept_std=float(residual.std(ddof=0)),
            ))
    return pd.DataFrame(output)


def _evaluate_mean_losses(losses, repetitions):
    """Same paired interval protocol as Phase 1b, for four extra references."""
    output, manifests, cache = [], [], {}
    for comparison, daily in losses.groupby("comparison", sort=False):
        daily = daily.sort_values("target_date")
        slices = [(int(fold), daily.loc[daily["fold"].eq(fold)])
                  for fold in sorted(daily["fold"].unique())]
        slices.append(("pooled", daily))
        for fold, rows in slices:
            rows = rows.reset_index(drop=True)
            identity = rows[DATE_KEYS]
            key = hashlib.sha256(pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()).hexdigest()
            if key not in cache:
                indices, info = make_bootstrap_indices(identity, repetitions=repetitions)
                cache[key] = indices, info, hashlib.sha256(indices.tobytes()).hexdigest()
            indices, info, digest = cache[key]
            mse_baseline = float(rows["loss_baseline"].mean())
            mse_candidate = float(rows["loss_candidate"].mean())
            if mse_baseline <= 0:
                raise ValueError("Relative MSE gain requires a positive baseline MSE")
            differences = rows["difference"].to_numpy()
            low, high = np.percentile(differences[indices].mean(axis=1), [2.5, 97.5])
            output.append(dict(
                comparison=comparison, target="simple_return", candidate=rows.iloc[0]["candidate"],
                baseline=rows.iloc[0]["baseline"], fold=fold, n=len(rows),
                mse_baseline=mse_baseline, mse_candidate=mse_candidate,
                G_percent=100.0 * (mse_baseline - mse_candidate) / mse_baseline,
                mean_loss_difference=float(differences.mean()), ci_low=float(low), ci_high=float(high),
                ci_scope="exploratory", units="return_squared", short_segments=info["short_segments"],
                analysis_scope=MEAN_SCOPE,
            ))
            manifests.append(dict(comparison=comparison, fold=fold, n=len(rows), index_key=key,
                                  indices_hash=digest, repetitions=repetitions, block_length=BLOCK_LENGTH,
                                  seed=BOOTSTRAP_SEED, analysis_scope=MEAN_SCOPE, **info))
    return dict(comparisons=pd.DataFrame(output), comparison_losses=losses,
                bootstrap_manifest=pd.DataFrame(manifests))


def analyze_mean_reference(predictions, fitting_means, repetitions=BOOTSTRAP_REPETITIONS):
    """Evaluate supplied training means frozen over each untrimmed fold.

    fitting_means needs fold, constant, n_train, train_start and train_end.
    Means must be computed on the approved fitting target dates outside this
    function. Validation labels are never used to estimate these constants.
    No new threshold is attached to these additional diagnostic comparisons.
    """
    stored = _validated_predictions(predictions)
    reference = _signed_reference(stored)
    means = fitting_means.copy()
    required = {"fold", "constant", "n_train", "train_start", "train_end"}
    if not required.issubset(means.columns):
        raise ValueError("Supplied fitting means must include fitting-period provenance")
    if "target" in means:
        means = means.loc[means["target"].eq("simple_return")].copy()
    if means["fold"].duplicated().any() or set(means["fold"]) != set(reference["fold"]):
        raise ValueError("Exactly one signed fitting mean is required for every validation fold")
    if not np.isfinite(means["constant"].to_numpy(dtype=float)).all() or not means["n_train"].gt(0).all():
        raise ValueError("Fitting means must be finite and use positive fitting sample sizes")
    for column in ("train_start", "train_end"):
        means[column] = pd.to_datetime(means[column], errors="raise")
        if means[column].isna().any() or means[column].ge("2024-01-01").any():
            raise ValueError("Fitting provenance must contain valid dates before 2024")
    for row in means.itertuples(index=False):
        first_validation = reference.loc[reference["fold"].eq(row.fold), "target_date"].min()
        if row.train_start > row.train_end or row.train_end >= first_validation:
            raise ValueError("Each fitting mean must precede its validation period")
    constants = means.set_index("fold")["constant"]
    tables = []
    for comparison, head in (("mean_zero", "past_mean"), ("B1_mean", "B1"),
                             ("M_P_mean", "M_P"), ("M_PV_mean", "M_PV")):
        source = reference if head == "past_mean" else stored.loc[stored["head"].eq(head)]
        _check_same_identity(source, reference)
        source = source.sort_values("target_date").reset_index(drop=True)
        if not source["target"].eq("simple_return").all() or not np.array_equal(source["y"], reference["y"]):
            raise ValueError("Signed head targets must exactly match the saved reference targets")
        daily = source[DATE_KEYS + ["target", "y", "pred"]].copy()
        frozen = daily["fold"].map(constants).to_numpy(dtype=float)
        if head == "past_mean":
            daily["pred"] = frozen
            daily["baseline_pred"] = 0.0
            baseline = "zero"
        else:
            daily["baseline_pred"] = frozen
            baseline = "past_mean"
        daily["loss_baseline"] = (daily["y"] - daily["baseline_pred"]) ** 2
        daily["loss_candidate"] = (daily["y"] - daily["pred"]) ** 2
        daily["difference"] = daily["loss_baseline"] - daily["loss_candidate"]
        daily["comparison"], daily["candidate"], daily["baseline"] = comparison, head, baseline
        daily["analysis_scope"] = MEAN_SCOPE
        tables.append(daily)
    evaluation = _evaluate_mean_losses(pd.concat(tables, ignore_index=True), repetitions)
    return dict(fitting_means=means.reset_index(drop=True), **evaluation)
