"""Chargement, nettoyage et découpage des données.

Le nettoyage ici est purement DÉTERMINISTE (pas d'apprentissage de statistiques),
donc il peut être appliqué avant le split sans fuite de données. Tout ce qui
« apprend » (imputation, scaling, encodage) est dans le Pipeline sklearn.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage de base, applicable aussi à de nouveaux clients."""
    df = df.copy()
    # Espaces parasites dans les chaînes
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    # TotalCharges contient des chaînes vides (clients avec Tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["Tenure"] == 0, "TotalCharges"] = 0.0
    # SeniorCitizen 0/1 -> Yes/No : c'est une variable catégorielle
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # float64 partout pour le numérique : signature MLflow stable
    df[config.NUMERIC_FEATURES] = df[config.NUMERIC_FEATURES].astype("float64")
    return df


def load_clean() -> pd.DataFrame:
    df = clean(load_raw())
    if config.TARGET in df.columns and df[config.TARGET].dtype != "int64":
        df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)
    return df


def get_split(df: pd.DataFrame | None = None):
    """Split stratifié, toujours identique grâce à random_state."""
    df = load_clean() if df is None else df
    X, y = df[config.FEATURES], df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )
