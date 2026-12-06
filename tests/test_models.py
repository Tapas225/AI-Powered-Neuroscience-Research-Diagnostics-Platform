import numpy as np
import pytest

from neurodx.models import MODELS, create_model, load_model
from neurodx.training import evaluate, patient_split


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_fit_predict_save_load(name, dataset, tmp_path):
    params = {"epochs": 2} if MODELS[name].family == "deep" else {}
    model = create_model(name, **params).fit(dataset.X, dataset.y)
    p = model.predict_proba(dataset.X[:20])
    assert p.shape == (20,) and ((p >= 0) & (p <= 1)).all()
    model.save(tmp_path)
    again = load_model(tmp_path, name)
    np.testing.assert_allclose(again.predict_proba(dataset.X[:20]), p, atol=1e-5)


def test_classical_baseline_learns(dataset):
    train, test = patient_split(dataset, test_frac=0.34)
    m = create_model("rf", n_estimators=100).fit(train.X, train.y)
    metrics = evaluate(test.y, m.predict_proba(test.X))
    assert metrics["auroc"] > 0.9


def test_patient_split_has_no_leakage(dataset):
    train, test = patient_split(dataset)
    assert not set(train.groups) & set(test.groups)


def test_load_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="neurodx train"):
        load_model(tmp_path, "rf")


def test_unknown_model():
    with pytest.raises(ValueError):
        create_model("transformer")


def test_old_feature_version_needs_retraining(dataset, tmp_path):
    m = create_model("rf", n_estimators=5).fit(dataset.X, dataset.y)
    d = m.save(tmp_path)
    (d / "feature_version").write_text("1")
    with pytest.raises(RuntimeError, match="Retrain"):
        load_model(tmp_path, "rf")
