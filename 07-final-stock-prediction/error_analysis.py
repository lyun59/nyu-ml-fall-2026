"""Error analysis of the development forecasts, added when the notebook was rebuilt.

Every table reuses forecasts already produced earlier in the same notebook run.
fold_training_length_check is the only function that fits networks: small GRU
and LSTM refits on one development fold. Nothing here reads files or uses 2024.

For a forecast p, the fitted mean m and the outcome y, the extra squared loss
over the mean splits exactly into two parts:

    (y - p)^2 - (y - m)^2 = (p - m)^2 - 2 (p - m)(y - m)
                          = spread cost - direction gain.

Moving away from the mean always costs (p - m)^2. It pays only when the move
points the same way as the surprise y - m. A model beats the mean only when
the direction gain exceeds the spread cost.
"""
import numpy as np
import pandas as pd
import torch
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from final_model import compute_features
import gru_pipeline
import lstm_pipeline

SCALE = 1e4  # sums of squared daily returns are shown in units of 1e-4
COLORS = {"GRU": "#257de0", "LSTM": "#f47230", "CNN": "#00b894"}
REGIMES = ("low", "middle", "high")


def decompose(frame):
    """Add the exact spread/direction split of the loss relative to the mean."""
    out = frame.copy()
    out["deviation"] = out.pred - out.mean_pred
    out["surprise"] = out.y - out.mean_pred
    out["spread_cost"] = out.deviation ** 2
    out["direction_gain"] = 2 * out.deviation * out.surprise
    out["excess"] = (out.y - out.pred) ** 2 - (out.y - out.mean_pred) ** 2
    np.testing.assert_allclose(out.excess, out.spread_cost - out.direction_gain, rtol=0, atol=1e-14)
    return out


def network_forecasts(run, means):
    """Seed-mean forecasts of the full-input network, beside each fold's fitted mean."""
    pred = run["ensemble_predictions"]
    pred = pred.loc[pred.variant.eq("full"), ["fold", "input_date", "target_date", "y", "pred"]]
    pred = pred.assign(mean_pred=pred.fold.map(means.set_index("fold")["constant"]))
    assert pred.mean_pred.notna().all()
    return decompose(pred.reset_index(drop=True))


def summarize(frame):
    """One row of the split for any group of forecast days."""
    moved = frame.deviation.abs() > 1e-12
    agree = np.sign(frame.deviation[moved]) == np.sign(frame.surprise[moved])
    mse_mean = float(np.mean(frame.surprise ** 2))
    mse_model = float(np.mean((frame.y - frame.pred) ** 2))
    return pd.Series(dict(
        n=len(frame),
        G_vs_mean_percent=100 * (1 - mse_model / mse_mean),
        spread_cost=SCALE * frame.spread_cost.sum(),
        direction_gain=SCALE * frame.direction_gain.sum(),
        excess_vs_mean=SCALE * frame.excess.sum(),
        forecast_sd_bp=1e4 * frame.pred.std(ddof=1),
        direction_corr=float(np.corrcoef(frame.deviation, frame.surprise)[0, 1]),
        sign_agreement=float(agree.mean()) if moved.any() else np.nan,
    ))


def _grouped(frame, key, order=None):
    table = pd.DataFrame({value: summarize(group) for value, group in frame.groupby(key)}).T
    table.index.name = key
    if order is not None:
        table = table.reindex(list(order))
    return table.astype({"n": int})


def by_fold(run, means):
    """Where the loss against the mean comes from, fold by fold."""
    forecasts = network_forecasts(run, means)
    table = _grouped(forecasts, "fold")
    epochs = run["selections"].set_index("fold")["selected_epoch"]
    table.insert(1, "selected_epoch", epochs.reindex(table.index).astype(int))
    np.testing.assert_allclose(table.excess_vs_mean / SCALE,
                               run["errors"].set_index("fold").cumulative_excess_squared_loss,
                               rtol=1e-9, atol=1e-15)
    table.index = table.index.astype(object)
    table.loc["pooled"] = summarize(forecasts)
    table.loc["pooled", "selected_epoch"] = np.nan
    return table.astype({"n": int})


def volatility_regimes(train, folds):
    """Label each validation day by the 20-day volatility known at its input close.

    The low/middle/high cut points are terciles of the same input over that
    fold's fitting period, so no validation day helps define its own regime.
    """
    aapl = train["AAPL"].reset_index(drop=True)
    features = compute_features({"AAPL": aapl})["AAPL"]
    vol = features.realized_vol_20.where(features.realized_vol_20_mask.eq(0))
    dates = pd.DatetimeIndex(aapl.Dt)
    rows, cuts = [], []
    for fold in folds.itertuples(index=False):
        first, last = dates.get_loc(fold.train_start), dates.get_loc(fold.train_end)
        fitting_inputs = vol.iloc[first - 1:last].dropna()
        low, high = fitting_inputs.quantile([1 / 3, 2 / 3])
        cuts.append(dict(fold=fold.fold, n_fitting_inputs=len(fitting_inputs),
                         low_upper_pct=100 * low, high_lower_pct=100 * high))
        for j in range(dates.get_loc(fold.validation_start), dates.get_loc(fold.validation_end) + 1):
            value = vol.iloc[j - 1]
            assert np.isfinite(value)
            regime = REGIMES[0] if value <= low else (REGIMES[2] if value > high else REGIMES[1])
            rows.append(dict(fold=fold.fold, target_date=dates[j], input_vol_20_pct=100 * value, regime=regime))
    return pd.DataFrame(rows), pd.DataFrame(cuts)


def by_regime(runs, means, regimes):
    """The same split by volatility regime, for every architecture."""
    tables = []
    for name, run in runs.items():
        forecasts = network_forecasts(run, means).merge(
            regimes, on=["fold", "target_date"], how="left", validate="one_to_one")
        assert forecasts.regime.notna().all()
        table = _grouped(forecasts, "regime", REGIMES)
        table["share_of_mean_sse_percent"] = 100 * forecasts.groupby("regime").surprise.apply(
            lambda s: (s ** 2).sum()).reindex(list(REGIMES)) / (forecasts.surprise ** 2).sum()
        tables.append(table.assign(architecture=name).reset_index())
    columns = ["architecture", "regime", "n", "share_of_mean_sse_percent", "G_vs_mean_percent",
               "spread_cost", "direction_gain", "excess_vs_mean", "direction_corr", "sign_agreement"]
    return pd.concat(tables, ignore_index=True)[columns]


def plot_cumulative_excess(runs, means, folds):
    """Running total of the extra squared loss over the mean, one panel per fold."""
    fig, axes = plt.subplots(1, len(folds), figsize=(13, 3.8), sharey=True)
    for ax, fold in zip(axes, folds.itertuples(index=False)):
        for name, run in runs.items():
            forecasts = network_forecasts(run, means)
            part = forecasts.loc[forecasts.fold.eq(fold.fold)].sort_values("target_date")
            ax.plot(part.target_date, SCALE * part.excess.cumsum(), color=COLORS[name],
                    linewidth=2, label=name)
        ax.axhline(0, color="#475569", linewidth=0.8)
        ax.set_title(f"Fold {fold.fold}: {fold.validation_start.year}-{fold.validation_end.year}", fontsize=10)
        ax.grid(axis="y", alpha=0.2)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Cumulative extra loss vs mean (1e-4)")
    axes[-1].legend(frameon=False, loc="upper left")
    fig.suptitle("Where each network loses to the fitted mean (above zero = worse than the mean)")
    fig.tight_layout()
    return fig


def fold_training_length_check(train, ridge, runs, fold=2):
    """Refit GRU and LSTM on one fold at both cells' selected epoch counts.

    The design is 2 x 2: cell type x number of epochs. Two of the four cells
    repeat refits already run in G001 and L001; their forecasts must match.
    Everything else (inputs, seeds, optimizer, dropout, batch order) is shared.
    """
    pipelines = {"GRU": (gru_pipeline, gru_pipeline.prepare_gru_data),
                 "LSTM": (lstm_pipeline, lstm_pipeline.prepare_lstm_data)}
    selected = {name: int(runs[name]["selections"].set_index("fold").selected_epoch[fold]) for name in pipelines}
    epoch_counts = sorted(set(selected.values()))
    manifest = gru_pipeline._manifest(ridge["fits"])
    spec = manifest.loc[manifest.fold.eq(fold)].iloc[0]
    end = ridge["folds"].validation_end.max()
    history = {"AAPL": train["AAPL"].loc[train["AAPL"].Dt.le(end)].reset_index(drop=True)}
    mean = float(ridge["means"].set_index("fold").constant[fold])
    rows, frames = [], []
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        for name, (module, prepare) in pipelines.items():
            data = prepare(history)
            X, y, dates = data["X"], data["y"], data["dates"]
            fitting = np.flatnonzero(dates.target_date.between(spec.train_start, spec.train_end).to_numpy())
            outer = np.flatnonzero(dates.target_date.between(spec.validation_start, spec.validation_end).to_numpy())
            assert len(fitting) == int(spec.n_train) and dates.target_date.iloc[outer[-1]] == spec.validation_end
            fit_X = torch.from_numpy(module._variant_array(X[fitting], "full"))
            outer_X = torch.from_numpy(module._variant_array(X[outer], "full"))
            fit_y = torch.from_numpy((y[fitting] * module.TARGET_MULTIPLIER).astype(np.float32))
            earlier = runs[name]["ensemble_predictions"]
            earlier = earlier.loc[earlier.fold.eq(fold) & earlier.variant.eq("full")]
            for n_epochs in epoch_counts:
                seed_forecasts = []
                for seed in module.SEEDS:
                    model, optimizer = module._model_and_optimizer(seed, float(y[fitting].mean()))
                    for epoch in range(1, n_epochs + 1):
                        module._train_epoch(model, optimizer, fit_X, fit_y, seed=seed, epoch=epoch)
                    seed_forecasts.append(module._predict(model, outer_X))
                frame = dates.iloc[outer][["target_date"]].reset_index(drop=True).assign(
                    cell=name, epochs=n_epochs, y=y[outer], pred=np.mean(seed_forecasts, axis=0), mean_pred=mean)
                repeat = n_epochs == selected[name]
                difference = np.nan
                if repeat:
                    assert earlier.target_date.tolist() == frame.target_date.tolist()
                    difference = float(np.max(np.abs(earlier.pred.to_numpy() - frame.pred.to_numpy())))
                    np.testing.assert_allclose(frame.pred, earlier.pred, rtol=0, atol=1e-9)
                frames.append(frame)
                rows.append(dict(cell=name, epochs=n_epochs, fits=len(module.SEEDS),
                                 epochs_source=f"{name} inner selection" if repeat else
                                 f"{[k for k, v in selected.items() if v == n_epochs][0]} inner selection",
                                 repeats_earlier_refit=repeat, max_abs_difference_from_earlier=difference,
                                 **summarize(decompose(frame))))
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
    return dict(table=pd.DataFrame(rows).astype({"n": int}), forecasts=pd.concat(frames, ignore_index=True),
                selected=selected, fold=fold, n_fits=sum(r["fits"] for r in rows))
