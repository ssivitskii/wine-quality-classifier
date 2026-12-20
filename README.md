# Wine Quality Classifier

Predicts whether a Portuguese *vinho verde* wine is **good** (expert quality score ≥ 7 out of 10)
from 11 physicochemical measurements and the wine type (red or white).

The model is a scikit-learn `RandomForestClassifier` with balanced class weights: only about 19% of
the wines are good, so the model is evaluated by ROC AUC and F1 rather than by accuracy. In
5-fold cross-validation on the training split it scored a higher ROC AUC than logistic regression
(0.83) and histogram gradient boosting (0.84).

## Data

[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) from the UCI Machine Learning
Repository (P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis, 2009), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original CSV files are included
unchanged in `data/`: 1,599 red and 4,898 white wines. Exact duplicate rows (1,177) are dropped
before the train/test split, so the same wine cannot appear in both; 5,320 wines remain.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Usage

Run the commands from the repository root.

Train the model (stratified 80/20 split, `random_state=42`) and print the metrics:

```bash
python -m wine_classifier train
```

```
5-fold CV ROC AUC (train split): 0.851 ± 0.015
Test ROC AUC: 0.874
Test F1 (good): 0.607
```

The full output also contains per-class precision and recall and the confusion matrix. The model
is saved to `models/wine_model.joblib`; put `--model-path PATH` before the subcommand to change it.

Predict one wine. Pass the type and the 11 measurements in the dataset's column order: fixed
acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur
dioxide, density, pH, sulphates, alcohol.

```bash
python -m wine_classifier predict --type white 6.6 0.16 0.4 1.5 0.044 48 143 0.9912 3.54 0.52 12.4
```

```
Predicted: good (P(good) = 0.726)
```

## Tests

```bash
python -m pytest
```

## Project structure

```
data/                 # UCI Wine Quality CSV files
wine_classifier/
  model.py            # data loading, training, evaluation, saving/loading, prediction
  __main__.py         # command-line interface
tests/
  test_classifier.py
```
