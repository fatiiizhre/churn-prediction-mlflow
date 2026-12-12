"""Pipelines de modèles : prétraitement + estimateur dans UN seul objet.

Avantage : MLflow sauvegarde tout ensemble (scaler, encodage, modèle). Plus de
scaler.joblib séparé ni de risque de désynchronisation en production.
"""
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src import config

RS = config.RANDOM_STATE


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [("num", numeric, config.NUMERIC_FEATURES),
         ("cat", categorical, config.CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def get_models(scale_pos_weight: float = 1.0) -> dict:
    """Dictionnaire nom -> estimateur. Le déséquilibre (~27 % de churn) est
    traité par class_weight / scale_pos_weight."""
    return {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced", random_state=RS),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=4, class_weight="balanced",
            n_jobs=-1, random_state=RS),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_depth=4,
            class_weight="balanced", random_state=RS),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", n_jobs=-1, random_state=RS),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            class_weight="balanced", n_jobs=-1, random_state=RS, verbose=-1),
    }


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


# Grilles de recherche (option --tune), volontairement petites
SEARCH_SPACES = {
    "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10]},
    "RandomForest": {"model__max_depth": [6, 10, None],
                     "model__min_samples_leaf": [2, 4, 8]},
    "XGBoost": {"model__max_depth": [2, 3, 5],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__n_estimators": [150, 300]},
    "LightGBM": {"model__num_leaves": [7, 15, 31],
                 "model__learning_rate": [0.03, 0.05, 0.1]},
    "HistGradientBoosting": {"model__max_depth": [3, 4, 6],
                             "model__learning_rate": [0.03, 0.05, 0.1]},
}
