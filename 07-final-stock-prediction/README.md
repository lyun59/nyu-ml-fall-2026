# Stock prediction

## Run from the supplied prices

1. Extract the archive into an empty, writable folder. Place the unchanged course files `evaluate_strategy.py` and `submission_summary.py` and the course `Data/` folder alongside the notebook. These three course inputs are excluded from the ZIP as specified in “What you hand in”.
2. Use a fresh Python 3 Jupyter kernel in that folder with NumPy, pandas, Matplotlib, scikit-learn and PyTorch. The notebook reports the versions used for the saved CPU run. No GPU, account, network access or installation cell is needed.
3. Open `Stock_Prediction_Assignment.ipynb` and run all cells in order. Training takes about 20–30 minutes on a laptop CPU and longer on a free Colab CPU. The last line of the given print cell should be `SUMMARY|END|complete`.

Every displayed experiment starts from the course inputs. The training and scoring calls operate on data frames in the running kernel. The package contains no experiment logs, precomputed predictions or score tables, and no module reads any file other than the course `Data/` CSVs and the two final parameter files. Both parameter files are supplied for standalone grading of `final_model.py`. Run All regenerates both files in the extracted folder before the first inference call. To verify this, start with a fresh extraction and move those two files aside before running. The saved outputs come from that check: a clean folder holding only this archive's files and the three course inputs, without the two parameter files, run top to bottom in a fresh kernel.

## How to trace a result

| Notebook stage | Where the calculation runs |
| --- | --- |
| Audit, plots, split and examples | Notebook sections 2–5, `final_model.py` and `development.development_folds` |
| Ridge, past means and extreme days | `development.run_ridge`, `ridge_pipeline.py`, `ridge_diagnostics.py` and `ridge_addons.py` |
| GRU, LSTM and causal CNN | `development.run_network` and the corresponding model, pipeline and reporting modules |
| Error breakdowns (†) and the O4 fold 2 check | `error_analysis.py`, which reuses the training functions in `gru_pipeline.py` and `lstm_pipeline.py` |
| Fold errors, selection and fresh production fit | Sections 8–10, `final_steps.refit`, `final_refit.py` and `frozen_lstm.py` |
| Daily forecasts, strategy and intervals | `final_steps.evaluate_holdout`, `final_evaluation.py`, `volatility_strategy.py` and `strategy_reporting.py` |
| Post-test checks restricted to development | `final_steps.o3` and `o3_transfer.py`, `development.run_cross` and `cross_asset_pipeline.py`, then `error_analysis.fold_training_length_check` |
| Required and extra grading entry points | `final_model.predict_next(history)` and `extra_objective.metric_test()` |

The 2024 comparison reproduces the originally selected model and strategy. No second model or rule is selected from that year. The additional development analyses never feed into the final weights or the test losses. As with any CPU neural fit, floating-point differences between environments can affect exact scores. The notebook shows the observed fold ranking and training choices next to the fixed refit settings.
