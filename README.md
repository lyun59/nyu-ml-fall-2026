# Machine Learning — NYU, Fall 2026

Coursework from Prof. Ken Perry's Machine Learning course at NYU ([course repository](https://github.com/kenperry-public/ML_Fall_2026)): five assignments, a midterm project and a final project. Each folder holds the notebook with every output saved, so the results can be read on GitHub without rerunning anything.

| # | Project | Methods |
|---|---|---|
| 1 | [HW1 · Ships in satellite images](01-hw1-ships-logistic-regression/) | Logistic regression, L1/L2 regularization, error analysis |
| 2 | [HW2 · Using machine learning for hedging](02-hw2-hedging-regression/) | Linear regression, cross-validation, hedged returns |
| 3 | [Midterm · Bankruptcy prediction](03-midterm-bankruptcy-prediction/) | Gradient boosting, cost-based threshold chosen inside CV, bootstrap |
| 4 | [HW3 (DL 1) · Ships with dense networks](04-hw3-ships-dense-nn/) | Keras dense networks, architecture search, paired-seed experiments |
| 5 | [HW4 (DL 2) · Ships with CNNs](05-hw4-ships-cnn/) | Convolutional networks, receptive fields, global pooling |
| 6 | [HW5 (RL 1) · American put with Q-learning](06-hw5-american-put-qlearning/) | Tabular Q-learning, binomial tree, exploring starts |
| 7 | [Final · Predicting stock returns](07-final-stock-prediction/) | Ridge, GRU, LSTM and causal CNN in PyTorch, volatility strategy |

---

## 1 · HW1: Ships in satellite images

**Notebook:** [`Ships_in_satellite_images.ipynb`](01-hw1-ships-logistic-regression/Ships_in_satellite_images.ipynb)

Classify 80×80 satellite image chips as *ship* or *no ship* with logistic regression on raw pixels. The required grayscale model reached 85% test accuracy, with 100% training accuracy. In the optional part I compared colour with grayscale (89.75% vs. 84.75% test accuracy), interpreted the coefficients, engineered a contrast feature and a centre-variation feature, ran an error analysis, and tuned L1/L2 regularization. L1 with C = 0.1 reached 89.25% using only 218 non-zero coefficients.

## 2 · HW2: Using machine learning for hedging

**Notebook:** [`Using_Machine_Learning_for_Hedging.ipynb`](02-hw2-hedging-regression/Using_Machine_Learning_for_Hedging.ipynb)

Regress AAPL's daily returns on SPY to estimate a hedge ratio, then compute the hedged returns. The SPY model has a mean 5-fold CV R² of 0.3268 and a test RMSE of 0.015159. Adding XLK raises the CV R² to 0.5480 and lowers test RMSE by 24.59%. The SPY slope then turns from +1.071 to −0.801, which the notebook explains through the overlap between the two ETFs (correlation 0.934, VIF 7.82).

## 3 · Midterm project: Bankruptcy prediction

**Notebook:** [`Bankruptcy_Project.ipynb`](03-midterm-bankruptcy-prediction/Bankruptcy_Project.ipynb)

Predict which companies go bankrupt in the following year from 66 financial attributes. Errors are scored by cost = 5 × missed bankruptcies + false alarms. The final model is a `HistGradientBoostingClassifier` whose decision threshold (0.16) is chosen by grouped cross-validation on the training data only. The extra work includes a bootstrap interval with nested thresholds, permutation importance with a negative control, joint-distress interaction features and a matched comparison between model families.

## 4 · HW3 (DL 1): Ships with dense neural networks

**Notebook:** [`Ships_Dense_NN.ipynb`](04-hw3-ships-dense-nn/Ships_Dense_NN.ipynb)

The same ship images, now with Keras dense networks. I counted parameters by hand, compared 12 depth and width settings on validation data, and chose the smallest network within six correct images of the best: one hidden layer of 16 units (102,433 parameters). It scores 97.00% on validation and 95.00% on test, against 85.50% for logistic regression. Optional E is a set of six experiments (colour, dropout, a matched parameter control, a bootstrap and more), each with its expectation stated before the run and compared on paired seeds.

## 5 · HW4 (DL 2): Ships with convolutional networks

**Notebook:** [`Ships_CNN.ipynb`](05-hw4-ships-cnn/Ships_CNN.ipynb)

Convolutional networks on the same data, with a grid over depth, number of filters and kernel size. The selected CNN (two convolutional layers, 8 filters, 3×3 kernels) has only 4,009 parameters and reaches 98.50% validation and 97.25% test accuracy, against 95.00% for the HW3 dense network with 102,433 parameters. The optional parts look at the learned filters, colour, seed-to-seed noise, larger receptive fields with global pooling, and a 40-epoch training check. The CSV/JSON files and the `optional_*` folders hold the results and weights saved by those runs.

## 6 · HW5 (RL 1): Pricing an American put with Q-learning

**Notebook:** [`American_Option_QLearning_Assignment.ipynb`](06-hw5-american-put-qlearning/American_Option_QLearning_Assignment.ipynb)

Price an American put on a 25-step binomial tree with tabular Q-learning, where each step samples a single next node (model-free). Starting every episode at the root gives 8.653 against the tree's 9.623 (−10.1%). With exploring starts the price is 9.383 (−2.5%), and the learned exercise boundary matches the tree exactly at 15 of 25 steps and within one level at 24. The extra credit tries visit-count diagnostics, a decaying learning rate α = 1/N, a large constant α with an expectation target, trees of 10 and 100 steps, and longer training.

## 7 · Final project: Predicting stock returns

**Notebook:** [`Stock_Prediction_Assignment.ipynb`](07-final-stock-prediction/Stock_Prediction_Assignment.ipynb) and the Python modules it imports

Forecast AAPL's next-day return, scored by mean squared error. Baselines come first (a zero forecast, a Ridge regression on the last five returns and a constant fitted mean), followed by a GRU, an LSTM and a causal CNN in PyTorch. Each network section states its hypothesis, shows the result and the errors, and names the next step those errors led to. The selected LSTM was frozen before testing on 2024: its MSE was 0.0002035964 against 0.0002033410 for the fitted mean, and all three paired intervals include zero, so no improvement can be claimed. A volatility-controlled strategy had an after-cost Sharpe ratio of 0.968 in 2024, against 1.291 for costed buy-and-hold.

The folder's own [README](07-final-stock-prediction/README.md) explains how to rerun it.

---

## Running the notebooks

The notebooks use NumPy, pandas, scikit-learn and Matplotlib; HW3 and HW4 also need TensorFlow/Keras, and the final project needs PyTorch.

- **Ships data (HW1, HW3, HW4).** `shipsnet.json` (344 MB) is too large for GitHub. Download it from [Kaggle: Ships in Satellite Imagery](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) and put it in a `Data/` folder next to the notebook.
- **HW2 and the midterm** include their data in `Data/`.
- **Final project.** Copy `Data/`, `evaluate_strategy.py` and `submission_summary.py` from the course repository's [`assignments/stock_prediction/stock_redesign/student/`](https://github.com/kenperry-public/ML_Fall_2026/tree/master/assignments/stock_prediction/stock_redesign/student) into the folder, then follow its README.

## Credits

The notebooks start from the course's assignment templates. `helper.py` (HW1–HW4) and `market_sim.py` (HW5) are course files, included unchanged so the notebooks run.
