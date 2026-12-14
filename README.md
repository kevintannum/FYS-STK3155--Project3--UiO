# FYS-STK3155 — Project 3: predicting satellite collision risk

**Authors:** Kevin Tannum, Jon Skauli, Emil Johannesson

Models for the [ESA Collision Avoidance Challenge](https://kelvins.esa.int/collision-avoidance-challenge/)
data: sequences of *conjunction data messages* (CDMs) issued in the days before a
predicted close approach between a satellite and another object. Each CDM carries a
collision risk `risk = log10(Pc)`. Using only CDMs issued at least two days before the
closest approach (TCA), we classify whether the final risk will be high (`risk >= -6`).

We compare a feed-forward neural network (FFNN), a recurrent neural network (RNN) and
XGBoost, together with logistic-regression baselines and the simple rule "flag if the
current risk is >= -6".

## Setup

The environment is pinned with [uv](https://docs.astral.sh/uv/getting-started/installation/)
(Python 3.11, CPU-only PyTorch):

```bash
uv sync                  # creates .venv from uv.lock
uv run jupyter lab       # or open the notebooks in VS Code with the .venv kernel
```

Run the notebooks from inside `Code/`. They read `../data/` and write to `../results/`.

## Repository layout

```
data/        train_data.zip, test_data.csv, test_data_private.csv
Code/
  read_data.py               shared data pipeline and scoring functions
  FFNN_classification.ipynb  FFNN (Kevin); helpers in ffnn_core.py and plot_style.py
  RNN_model.ipynb            RNN (Jon); helpers in RNN_funcs.py
  XGBoost.ipynb              XGBoost (Emil)
  comparisons.ipynb          compares all models on the test set
results/
  FFNN_classification/       FFNN figures and tables
  RNN_model/                 RNN figures
  predictions/               saved test predictions (ffnn.npz, rnn.npz, xgboost.npz)
  comparisons/               ROC, precision-recall and confusion-matrix figures, metric tables
bin/                         archived FFNN regression study (not used in the report)
```

## How to reproduce

1. Run `FFNN_classification.ipynb`, `RNN_model.ipynb` and `XGBoost.ipynb`. Each one saves
   its test-set probabilities and frozen decision threshold to `results/predictions/`.
2. Run `comparisons.ipynb`. It reads the saved predictions and produces the comparison
   figures and tables in `results/comparisons/`. It also fits the logistic-regression
   baselines.

## Shared data pipeline

All three models use `read_data.build_shared_datasets()`, so they are trained and tested
on the same events and use the same cross-validation folds (seed 3155):

* **Training set:** all of `train_data.zip` (8 293 events, 66 high-risk). Fitting,
  hyper-parameter selection and threshold choice happen here, using 5-fold stratified
  cross-validation.
* **Test set:** the official competition test set (2 167 events, 150 high-risk). It is
  used only for the final evaluation.

Preprocessing is fitted on the training events only: `log10` of the heavy-tailed columns,
median imputation, standardisation, and PCA keeping 95 % of the variance. The current
risk columns and `time_to_tca` bypass the PCA. The FFNN and XGBoost use per-event
aggregates of the CDM sequence, while the RNN uses the full padded sequence.
