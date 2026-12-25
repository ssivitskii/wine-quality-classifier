<div align="center">

# 🍷 Wine Quality Classifier

**Tell a good wine from an ordinary one using its lab measurements.**

[![Tests](https://github.com/ssivitskii/wine-quality-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/ssivitskii/wine-quality-classifier/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Test ROC AUC](https://img.shields.io/badge/test%20ROC%20AUC-0.874-6C5CE7)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

<img src="docs/overview.png" alt="Distribution of quality scores with the good-wine threshold, and the test set confusion matrix" width="860">

</div>

## ✨ Overview

Given 11 physicochemical measurements of a Portuguese *vinho verde* and its type (red or white),
the classifier predicts whether experts would rate it **good**, a quality score of 7 or more out
of 10, and reports the probability.

- **Model:** scikit-learn `RandomForestClassifier` with balanced class weights
- **Data:** the [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset, included in `data/`
- **Evaluation:** stratified 80/20 train/test split, 5-fold cross-validation on the training part
- **Interface:** a small command-line tool with `train` and `predict` commands

Only 19% of the wines are good, so the model is judged by ROC AUC and F1 rather than accuracy:
always answering "not good" would already be 81% accurate.

## 🚀 Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/ssivitskii/wine-quality-classifier.git
cd wine-quality-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m wine_classifier train
python -m wine_classifier predict --type white 6.6 0.16 0.4 1.5 0.044 48 143 0.9912 3.54 0.52 12.4
```

## 🛠 Usage

Run the commands from the repository root.

### Train

```bash
python -m wine_classifier train
```

```text
5-fold CV ROC AUC (train split): 0.851 ± 0.015
Test ROC AUC: 0.874
Test F1 (good): 0.607
...
Model saved to models/wine_model.joblib
```

The full output also includes a per-class report and the confusion matrix.

### Predict

Pass the wine type and the 11 measurements in the dataset's column order:

| # | Measurement | # | Measurement | # | Measurement |
|:-:|---|:-:|---|:-:|---|
| 1 | fixed acidity | 5 | chlorides | 9 | pH |
| 2 | volatile acidity | 6 | free sulfur dioxide | 10 | sulphates |
| 3 | citric acid | 7 | total sulfur dioxide | 11 | alcohol |
| 4 | residual sugar | 8 | density | | |

```bash
python -m wine_classifier predict --type white 6.6 0.16 0.4 1.5 0.044 48 143 0.9912 3.54 0.52 12.4
```

```text
Predicted: good (P(good) = 0.726)
```

Use `--model-path PATH` before the command to store or load the model elsewhere,
for example `python -m wine_classifier --model-path my_model.joblib train`.

## 📊 Results

Held-out test set of 1,064 wines (202 good), `random_state=42`, scikit-learn 1.10:

| Class    | Precision | Recall | F1-score |
|----------|:---------:|:------:|:--------:|
| not good |   0.91    |  0.89  |   0.90   |
| good     |   0.58    |  0.63  |   0.61   |
| **ROC AUC** | | | **0.874** |

The model finds about two thirds of the good wines, and a bit more than half of the wines it
calls good really are. Other scikit-learn versions build slightly different forests: with 1.3.2
the test ROC AUC is 0.872 and F1 0.550.

In cross-validation on the training part the random forest scored a higher ROC AUC (0.85) than
histogram gradient boosting (0.84) and logistic regression (0.83).

## 📦 Data

[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) by P. Cortez, A. Cerdeira,
F. Almeida, T. Matos and J. Reis (2009), from the UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original CSV files are included
unchanged: 1,599 red and 4,898 white wines.

1,177 rows are exact duplicates. They are dropped before the train/test split so that the same
wine cannot appear in both; 5,320 wines remain.

## 🧪 Tests

```bash
python -m pytest
```

The tests check data loading, model quality, predictions for two wines from the dataset, input
validation and the CLI end to end. They also run on every push via GitHub Actions on Python 3.11–3.13.

## 📁 Project structure

```text
wine-quality-classifier/
├── data/
│   ├── winequality-red.csv
│   └── winequality-white.csv
├── wine_classifier/
│   ├── model.py        # data loading, training, evaluation, saving/loading, prediction
│   └── __main__.py     # command-line interface
├── tests/
│   └── test_classifier.py
├── docs/
│   └── overview.png
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## 📄 License

The code is released under the [MIT License](LICENSE). The data in `data/` keeps its own
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; see [Data](#-data) for attribution.
