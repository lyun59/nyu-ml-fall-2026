"""Paired CNN evidence from supplied predictions, without fitting or file reads.

The seven baseline/volume comparisons keep the existing evaluator and criteria.
Four matched architecture comparisons are descriptive only: beating a prior
network does not establish improvement over zero, B1 or the frozen past mean.
Losses and intervals use raw simple-return squared units.
"""
import hashlib

import numpy as np
import pandas as pd

from gru_reporting import KEYS, VARIANTS, _prediction_table, _same_labels, evaluate_gru
from ridge_diagnostics import (BLOCK_LENGTH, BOOTSTRAP_REPETITIONS, BOOTSTRAP_SEED,
                               make_bootstrap_indices)


ARCHITECTURE_COMPARISONS = (
    ("full_LSTM", "LSTM", "full", "CNN_full", "LSTM_full", "primary"),
    ("ablated_LSTM", "LSTM", "without_continuous_volume", "CNN_without_continuous_volume",
     "LSTM_without_continuous_volume", "secondary"),
    ("full_GRU", "GRU", "full", "CNN_full", "GRU_full", "context"),
    ("ablated_GRU", "GRU", "without_continuous_volume", "CNN_without_continuous_volume",
     "GRU_without_continuous_volume", "context"),
)
DESCRIPTIVE_RULE = "Descriptive architecture comparison; no additional pass/fail criterion"


def evaluate_cnn(ensemble_predictions, ridge_predictions, signed_means,
                 gru_ensemble_predictions, lstm_ensemble_predictions,
                 dropped_dates=None, repetitions=BOOTSTRAP_REPETITIONS):
    """Return seven baseline/volume and four matched architecture comparisons.

    The original tail dates are applied identically to every prediction without
    reranking or renumbering row identities. Bootstrap samples remain within
    folds and contiguous retained segments. Identical identities reuse the same
    paired indices across all eleven comparisons. All development intervals are
    exploratory; tail intervals additionally condition on the fixed exclusion.
    """
    result = evaluate_gru(ensemble_predictions, ridge_predictions, signed_means,
                          dropped_dates=dropped_dates, repetitions=repetitions)
    criteria = result["criteria"].copy()
    criteria["hypothesis"] = criteria.hypothesis.replace(
        {"GRU_full": "CNN_full", "GRU_volume": "CNN_volume"})
    criteria["interpretation"] = criteria.interpretation.str.replace("GRU", "CNN", regex=False)
    result["criteria"] = criteria

    cnn = {variant: _prediction_table(ensemble_predictions.loc[ensemble_predictions.variant.eq(variant)])
           for variant in VARIANTS}
    peers = {}
    for family, supplied in (("GRU", gru_ensemble_predictions), ("LSTM", lstm_ensemble_predictions)):
        if "variant" not in supplied or set(supplied.variant) != set(VARIANTS):
            raise ValueError(f"Exactly the full and without_continuous_volume {family} ensembles are required")
        peers[family] = {
            variant: _prediction_table(supplied.loc[supplied.variant.eq(variant)])
            for variant in VARIANTS
        }
    reference = cnn["full"]
    for peer in [*cnn.values(), *peers["GRU"].values(), *peers["LSTM"].values()]:
        _same_labels(reference, peer)
    original_counts = reference.groupby("fold").size().to_dict()
    original_counts["pooled"] = len(reference)
    scope = "exploratory development; full validation sample"
    if dropped_dates is not None:
        # evaluate_gru already validated the supplied dates and optional row identities.
        drop = pd.to_datetime(dropped_dates.target_date, errors="raise")
        cnn = {name: table.loc[~table.target_date.isin(drop)].reset_index(drop=True)
               for name, table in cnn.items()}
        peers = {family: {name: table.loc[~table.target_date.isin(drop)].reset_index(drop=True)
                          for name, table in variants.items()}
                 for family, variants in peers.items()}
        scope = "exploratory; conditional on the fixed historical tail exclusion"

    losses = []
    for comparison, family, variant, candidate, baseline, role in ARCHITECTURE_COMPARISONS:
        daily = cnn[variant][KEYS + ["y", "pred"]].copy()
        _same_labels(daily, peers[family][variant])
        daily["baseline_pred"] = peers[family][variant].pred.to_numpy()
        daily["loss_baseline"] = (daily.y - daily.baseline_pred) ** 2
        daily["loss_candidate"] = (daily.y - daily.pred) ** 2
        daily["difference"] = daily.loss_baseline - daily.loss_candidate
        daily["comparison"], daily["candidate"], daily["baseline"] = comparison, candidate, baseline
        daily["target"], daily["analysis_scope"] = "simple_return", scope
        daily["comparison_role"] = role
        losses.append(daily)
    losses = pd.concat(losses, ignore_index=True)

    output, manifests, cache = [], [], {}
    for comparison, _, _, candidate, baseline, role in ARCHITECTURE_COMPARISONS:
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
                comparison_role=role, decision_rule=DESCRIPTIVE_RULE,
            ))
            manifests.append(dict(
                comparison=comparison, fold=fold, n=len(rows), index_key=key, indices_hash=digest,
                repetitions=repetitions, block_length=BLOCK_LENGTH, seed=BOOTSTRAP_SEED,
                ci_scope="exploratory", analysis_scope=scope, comparison_role=role,
                decision_rule=DESCRIPTIVE_RULE, **info,
            ))
    result["architecture_comparisons"] = pd.DataFrame(output)
    result["architecture_losses"] = losses
    result["architecture_bootstrap_manifest"] = pd.DataFrame(manifests)
    return result
