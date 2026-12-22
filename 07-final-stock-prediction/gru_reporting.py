"""Paired, supplied-table evaluation of the predeclared first GRU experiment.

No data files are read, no model is fitted, and no settings are selected here.
Inputs and outputs use raw simple returns, not the network's percent units.
"""
import hashlib

import numpy as np
import pandas as pd

from ridge_diagnostics import (make_bootstrap_indices, BLOCK_LENGTH,
                               BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED)


KEYS = ["fold", "row_id", "target_date"]
VARIANTS = ("full", "without_continuous_volume")
COMPARISONS = (
    ("full_zero", "full", "zero"),
    ("full_B1", "full", "B1"),
    ("full_mean", "full", "signed_fitting_mean"),
    ("ablated_zero", "without_continuous_volume", "zero"),
    ("ablated_B1", "without_continuous_volume", "B1"),
    ("ablated_mean", "without_continuous_volume", "signed_fitting_mean"),
    ("full_ablated", "full", "without_continuous_volume"),
)


def _prediction_table(frame):
    required = {*KEYS, "y", "pred"}
    if not required.issubset(frame) or frame.empty:
        raise ValueError("Each prediction table needs nonempty dates, folds, row IDs, y and pred")
    out = frame.copy()
    out["target_date"] = pd.to_datetime(out["target_date"], errors="raise")
    if out.target_date.isna().any() or out.target_date.ge("2024-01-01").any():
        raise ValueError("Only development dates before 2024 are allowed")
    if out.target_date.duplicated().any():
        raise ValueError("Use one ensemble prediction per target date, not individual seeds")
    if not np.isfinite(out[["fold", "row_id", "y", "pred"]].to_numpy(dtype=float)).all():
        raise ValueError("Included identities, labels and predictions must be finite")
    for name in ["fold", "row_id"]:
        if not out[name].eq(out[name].astype(int)).all():
            raise ValueError("Folds and original row IDs must be integers")
        out[name] = out[name].astype(int)
    if set(out.fold) != {1, 2, 3, 4}:
        raise ValueError("The predeclared criterion requires all four development folds")
    if "target" in out and not out.target.eq("simple_return").all():
        raise ValueError("GRU reports must use the signed simple-return target")
    out = out.sort_values("target_date").reset_index(drop=True)
    if not out.row_id.is_monotonic_increasing or out.row_id.duplicated().any():
        raise ValueError("Original row IDs must preserve chronological order and holes")
    return out


def _same_labels(reference, peer):
    if len(reference) != len(peer) or not np.array_equal(reference[KEYS].to_numpy(), peer[KEYS].to_numpy()):
        raise ValueError("All comparisons must share exactly the same original row identities")
    if not np.array_equal(reference.y.to_numpy(), peer.y.to_numpy()):
        raise ValueError("Paired predictions must preserve the original unrounded target labels")


def _validated_means(signed_means, reference):
    required = {"fold", "constant", "train_start", "train_end", "n_train"}
    if not required.issubset(signed_means):
        raise ValueError("Signed means need the saved fitting-date/count provenance")
    means = signed_means.copy()
    if "target" in means:
        means = means.loc[means.target.eq("simple_return")].copy()
    if means.fold.duplicated().any() or set(means.fold) != set(reference.fold):
        raise ValueError("Exactly one signed fitting mean per fold is required")
    if not np.isfinite(means.constant.to_numpy(dtype=float)).all() or not means.n_train.gt(0).all():
        raise ValueError("Signed fitting means must be finite with positive fitting counts")
    for name in ["train_start", "train_end"]:
        means[name] = pd.to_datetime(means[name], errors="raise")
        if means[name].isna().any():
            raise ValueError("Fitting means need valid fitting dates")
    for row in means.itertuples(index=False):
        first_target = reference.loc[reference.fold.eq(row.fold), "target_date"].min()
        if not row.train_start <= row.train_end < first_target:
            raise ValueError("Each mean's fitting period must precede its own validation")
    return means.set_index("fold").constant


def evaluate_gru(ensemble_predictions, ridge_predictions, signed_means,
                 dropped_dates=None, repetitions=BOOTSTRAP_REPETITIONS):
    """Seven fixed comparisons with shared paired block samples and fixed criteria.

    dropped_dates is the supplied historical exclusion list, never a newly
    ranked list. Original row IDs survive filtering, so bootstrap blocks cannot
    bridge removed observations. Every CI remains exploratory; trimmed CIs are
    also conditional on excluding those already selected extreme dates.
    """
    if "variant" not in ensemble_predictions or set(ensemble_predictions.variant) != set(VARIANTS):
        raise ValueError("Exactly the full and without_continuous_volume ensembles are required")
    peers = {variant: _prediction_table(ensemble_predictions.loc[ensemble_predictions.variant.eq(variant)])
             for variant in VARIANTS}
    reference = peers["full"]
    _same_labels(reference, peers["without_continuous_volume"])
    if "head" not in ridge_predictions:
        raise ValueError("Saved Ridge predictions must identify the B1 head")
    peers["B1"] = _prediction_table(ridge_predictions.loc[ridge_predictions["head"].eq("B1")])
    _same_labels(reference, peers["B1"])
    means = _validated_means(signed_means, reference)
    original_counts = reference.groupby("fold").size().to_dict()
    original_counts["pooled"] = len(reference)
    scope = "exploratory development; full validation sample"
    if dropped_dates is not None:
        if not isinstance(dropped_dates, pd.DataFrame) or "target_date" not in dropped_dates or dropped_dates.empty:
            raise ValueError("Tail exclusion must supply a nonempty historical target-date table")
        drop = dropped_dates.copy()
        drop["target_date"] = pd.to_datetime(drop.target_date, errors="raise")
        if drop.target_date.isna().any() or drop.target_date.duplicated().any():
            raise ValueError("Tail dates must be unique and valid")
        if not set(drop.target_date).issubset(set(reference.target_date)):
            raise ValueError("Every supplied tail date must occur in the original paired predictions")
        matched = reference.set_index("target_date").loc[drop.target_date]
        for name in ["fold", "row_id"]:
            if name in drop and not np.array_equal(drop[name].to_numpy(), matched[name].to_numpy()):
                raise ValueError("Tail-date identity differs from the historical prediction table")
        peers = {name: table.loc[~table.target_date.isin(drop.target_date)].reset_index(drop=True)
                 for name, table in peers.items()}
        if set(peers["full"].fold) != {1, 2, 3, 4}:
            raise ValueError("The tail check must retain observations in all four folds")
        scope = "exploratory; conditional on the fixed historical tail exclusion"
    losses = []
    for comparison, candidate, baseline in COMPARISONS:
        daily = peers[candidate][KEYS + ["y", "pred"]].copy()
        if baseline == "zero":
            daily["baseline_pred"] = 0.0
        elif baseline == "signed_fitting_mean":
            daily["baseline_pred"] = daily.fold.map(means)
        else:
            _same_labels(daily, peers[baseline])
            daily["baseline_pred"] = peers[baseline].pred.to_numpy()
        daily["loss_baseline"] = (daily.y - daily.baseline_pred) ** 2
        daily["loss_candidate"] = (daily.y - daily.pred) ** 2
        daily["difference"] = daily.loss_baseline - daily.loss_candidate
        daily["comparison"], daily["candidate"], daily["baseline"] = comparison, candidate, baseline
        daily["target"], daily["analysis_scope"] = "simple_return", scope
        losses.append(daily)
    losses = pd.concat(losses, ignore_index=True)
    output, manifests, cache = [], [], {}
    for comparison, candidate, baseline in COMPARISONS:
        daily = losses.loc[losses.comparison.eq(comparison)].sort_values("target_date")
        slices = [(int(fold), daily.loc[daily.fold.eq(fold)]) for fold in sorted(daily.fold.unique())]
        slices.append(("pooled", daily))
        for fold, rows in slices:
            rows = rows.reset_index(drop=True)
            identity = rows[KEYS]
            key = hashlib.sha256(pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()).hexdigest()
            if key not in cache:
                indices, info = make_bootstrap_indices(identity, repetitions=repetitions)
                cache[key] = indices, info, hashlib.sha256(indices.tobytes()).hexdigest()
            indices, info, digest = cache[key]
            baseline_mse = float(rows.loss_baseline.mean())
            candidate_mse = float(rows.loss_candidate.mean())
            if baseline_mse <= 0:
                raise ValueError("Relative MSE improvement requires positive baseline MSE")
            differences = rows.difference.to_numpy()
            low, high = np.percentile(differences[indices].mean(axis=1), [2.5, 97.5])
            output.append(dict(
                comparison=comparison, target="simple_return", candidate=candidate, baseline=baseline,
                fold=fold, n=len(rows), n_original=int(original_counts[fold]),
                n_dropped=int(original_counts[fold] - len(rows)),
                mse_baseline=baseline_mse, mse_candidate=candidate_mse,
                G_percent=100 * (baseline_mse - candidate_mse) / baseline_mse,
                mean_loss_difference=float(differences.mean()), ci_low=float(low), ci_high=float(high),
                ci_scope="exploratory", units="return_squared", analysis_scope=scope,
                short_segments=info["short_segments"], n_segments=info["n_segments"],
            ))
            manifests.append(dict(comparison=comparison, fold=fold, n=len(rows), index_key=key,
                                  indices_hash=digest, repetitions=repetitions, block_length=BLOCK_LENGTH,
                                  seed=BOOTSTRAP_SEED, ci_scope="exploratory", analysis_scope=scope, **info))
    comparisons = pd.DataFrame(output)
    return dict(comparisons=comparisons, comparison_losses=losses,
                bootstrap_manifest=pd.DataFrame(manifests), criteria=evaluate_gru_criteria(comparisons))


def evaluate_gru_criteria(comparisons):
    """Literal G001 criteria, including components; no H1 cutoff is imported."""
    table = comparisons.copy()
    table["fold"] = table.fold.astype(str)
    if table.duplicated(["comparison", "fold"]).any():
        raise ValueError("Criterion input must have one row per comparison and fold")
    pooled = table.loc[table.fold.eq("pooled")].set_index("comparison")
    scope = str(pooled.iloc[0]["analysis_scope"]) if "analysis_scope" in pooled else "exploratory development"
    records = []

    def add(hypothesis, criterion, met, observed, threshold, interpretation):
        records.append(dict(hypothesis=hypothesis, target="simple_return", criterion=criterion,
                            criterion_met=bool(met), observed=observed, threshold=threshold,
                            interpretation=interpretation, ci_scope="exploratory", analysis_scope=scope))

    full_ci = []
    for comparison in ["full_zero", "full_B1", "full_mean"]:
        lower = float(pooled.loc[comparison, "ci_low"])
        full_ci.append(lower > 0)
        add("GRU_full", comparison + "_ci_positive", lower > 0, lower, "Pooled paired CI lower bound > 0",
            "Full ensemble improves on this baseline with exploratory paired evidence")

    def positive_folds(comparison):
        rows = table.loc[table.comparison.eq(comparison) & ~table.fold.eq("pooled")]
        if set(rows.fold) != {"1", "2", "3", "4"} or len(rows) != 4:
            raise ValueError("Fold-stability criterion requires exactly folds 1–4")
        return int(rows.G_percent.gt(0).sum())

    full_positive = positive_folds("full_mean")
    add("GRU_full", "positive_folds_vs_mean", full_positive >= 3, full_positive,
        "G > 0 versus mean in at least 3 of 4 folds", "Point improvement is present across most periods")
    add("GRU_full", "overall", all(full_ci) and full_positive >= 3,
        f"positive pooled intervals={sum(full_ci)}/3; positive folds versus mean={full_positive}/4",
        "All three pooled baseline CIs positive AND at least 3 positive folds versus mean",
        "Predeclared evidence criterion for incremental signed-return prediction")
    volume_lower = float(pooled.loc["full_ablated", "ci_low"])
    volume_positive = positive_folds("full_ablated")
    add("GRU_volume", "pooled_ci_positive", volume_lower > 0, volume_lower,
        "Pooled ablated-minus-full loss CI lower bound > 0", "Continuous volume improves the matched GRU")
    add("GRU_volume", "positive_folds", volume_positive >= 3, volume_positive,
        "Full-versus-ablated G > 0 in at least 3 of 4 folds", "Volume point improvement is present across most periods")
    add("GRU_volume", "overall", volume_lower > 0 and volume_positive >= 3,
        f"pooled CI low={volume_lower:.12g}; positive folds={volume_positive}/4",
        "Pooled ablated-minus-full CI positive AND at least 3 positive folds",
        "Predeclared evidence criterion for continuous volume in this architecture")
    return pd.DataFrame(records)
