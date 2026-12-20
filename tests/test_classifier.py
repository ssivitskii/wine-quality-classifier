import numpy as np
import pytest

from wine_classifier import model as m
from wine_classifier.__main__ import main

# Wines from the dataset: red row 1 (quality 5) and white row 14 (quality 7).
POOR_RED = [7.4, 0.7, 0.0, 1.9, 0.076, 11, 34, 0.9978, 3.51, 0.56, 9.4]
GOOD_WHITE = [6.6, 0.16, 0.4, 1.5, 0.044, 48, 143, 0.9912, 3.54, 0.52, 12.4]


@pytest.fixture(scope="module")
def trained():
    return m.train()


def test_load_data_has_both_types_without_duplicates():
    X, quality = m.load_data()
    assert X.shape[1] == len(m.FEATURES)
    assert set(np.unique(X[:, -1])) == {0.0, 1.0}
    assert len(np.unique(np.column_stack([X, quality]), axis=0)) == len(X)
    assert quality.min() >= 0 and quality.max() <= 10


def test_model_beats_chance(trained):
    assert trained.test_roc_auc >= 0.8
    assert trained.cv_roc_auc.mean() >= 0.8
    assert trained.test_f1 >= 0.5


@pytest.mark.parametrize("wine_type, measurements, expected", [("red", POOR_RED, "not good"), ("white", GOOD_WHITE, "good")])
def test_predicts_typical_wines(trained, wine_type, measurements, expected):
    label, p_good = m.predict(trained.model, wine_type, measurements)
    assert label == expected
    assert 0.0 <= p_good <= 1.0


@pytest.mark.parametrize(
    "wine_type, measurements",
    [
        ("rose", POOR_RED),
        ("red", POOR_RED[:-1]),
        ("red", [*POOR_RED[:-1], -1.0]),
        ("red", [*POOR_RED[:-1], float("nan")]),
    ],
)
def test_rejects_invalid_input(trained, wine_type, measurements):
    with pytest.raises(ValueError):
        m.predict(trained.model, wine_type, measurements)


def test_cli_train_then_predict(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    assert main(["--model-path", str(model_path), "train"]) == 0
    assert model_path.exists()

    args = ["--model-path", str(model_path), "predict", "--type", "white", *map(str, GOOD_WHITE)]
    assert main(args) == 0
    assert "Predicted: good" in capsys.readouterr().out


def test_cli_predict_without_model(tmp_path, capsys):
    args = ["--model-path", str(tmp_path / "missing.joblib"), "predict", "--type", "red", *map(str, POOR_RED)]
    assert main(args) == 1
    assert "Run `python -m wine_classifier train` first" in capsys.readouterr().err
