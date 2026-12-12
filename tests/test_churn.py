"""Tests rapides : python -m pytest -q"""
import pandas as pd
import pytest

from src import config, data, pipeline as pl
from src.evaluation import best_threshold, compute_metrics


@pytest.fixture(scope="module")
def split():
    return data.get_split()


def test_clean_handles_blank_total_charges():
    raw = data.load_raw()
    assert (raw["TotalCharges"].astype(str).str.strip() == "").any()  # le piège existe
    cleaned = data.clean(raw)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert set(cleaned["SeniorCitizen"].unique()) <= {"Yes", "No"}


def test_split_is_stratified_and_disjoint(split):
    X_tr, X_te, y_tr, y_te = split
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert list(X_tr.columns) == config.FEATURES      # pas de customerID ni de cible


def test_split_is_reproducible():
    a, _, _, _ = data.get_split()
    b, _, _, _ = data.get_split()
    assert a.index.equals(b.index)


def test_pipeline_predicts_and_ignores_unknown_category(split):
    X_tr, X_te, y_tr, _ = split
    pipe = pl.make_pipeline(pl.get_models()["LogisticRegression"]).fit(X_tr, y_tr)
    x = X_te.head(2).copy()
    x.loc[x.index[0], "PaymentMethod"] = "Bitcoin"    # catégorie jamais vue
    p = pipe.predict_proba(x)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_threshold_and_metrics():
    y = pd.Series([0, 0, 1, 1, 0, 1])
    proba = pd.Series([.1, .2, .8, .6, .3, .9]).to_numpy()
    t = best_threshold(y, proba)
    assert 0.1 <= t <= 0.9
    m = compute_metrics(y, proba, t)
    assert m["test_recall"] == 1.0 and m["test_roc_auc"] == 1.0
