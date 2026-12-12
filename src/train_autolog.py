"""Démo : suivi AUTOMATIQUE avec mlflow.sklearn.autolog() (partie 6 de l'énoncé).

Comparez dans l'interface MLflow avec le suivi MANUEL de src/train.py :
autolog = 3 lignes, mais métriques/artefacts non choisis par vous.
"""
import mlflow
from sklearn.metrics import roc_auc_score

from src import config, data, pipeline as pl

mlflow.set_tracking_uri(config.TRACKING_URI)
mlflow.set_experiment(config.AUTOLOG_EXPERIMENT_NAME)
mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True,
                       serialization_format="cloudpickle")

X_train, X_test, y_train, y_test = data.get_split()
pipe = pl.make_pipeline(pl.get_models()["RandomForest"])

with mlflow.start_run(run_name="RandomForest-autolog"):
    pipe.fit(X_train, y_train)          # params + modèle loggés automatiquement
    # Les métriques sur données de test ne sont PAS automatiques sans mlflow.evaluate :
    mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
print("Run autolog terminé -> voir l'expérience", config.AUTOLOG_EXPERIMENT_NAME)
