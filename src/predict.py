"""Charge le modèle 'champion' depuis le Model Registry et prédit.

Usage :  python -m src.predict            (3 clients d'exemple)
         python -m src.predict clients.csv (fichier au même format que le dataset)
"""
import json
import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from src import config, data


def load_champion():
    """Retourne (modèle, seuil, infos). Registre MLflow d'abord, sinon copie exportée."""
    try:
        mlflow.set_tracking_uri(config.TRACKING_URI)
        uri = f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}"
        model = mlflow.sklearn.load_model(uri)
        mv = mlflow.MlflowClient().get_model_version_by_alias(
            config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS)
        info = {"source": "registry", "version": mv.version, **mv.tags}
        return model, float(mv.tags.get("threshold", 0.5)), info
    except Exception as exc:  # registre absent (ex. conteneur Docker)
        if not (config.EXPORT_DIR / "threshold.json").exists():
            raise RuntimeError("Aucun modèle trouvé : lancez d'abord `python -m src.train`") from exc
        meta = json.loads((config.EXPORT_DIR / "threshold.json").read_text())
        model = mlflow.sklearn.load_model(str(config.EXPORT_DIR))
        return model, meta["threshold"], {"source": "exported_model", **meta}


def predict_df(df: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    """df au format brut (colonnes du dataset). Retourne proba + décision."""
    X = data.clean(df)[config.FEATURES]
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_proba"] = proba.round(4)
    out["churn_pred"] = (proba >= threshold).astype(int)
    return out


if __name__ == "__main__":
    model, thr, info = load_champion()
    print(f"Modèle chargé : {info}  | seuil = {thr:.2f}")
    raw = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else data.load_raw().sample(3, random_state=1)
    res = predict_df(raw, model, thr)
    show = [c for c in ["customerID", "Contract", "Tenure", "MonthlyCharges",
                        "churn_proba", "churn_pred"] if c in res.columns]
    print(res[show].to_string(index=False))
