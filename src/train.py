"""Entraîne plusieurs modèles, suit tout avec MLflow, enregistre le champion.

Usage (depuis la racine du projet) :
    python -m src.train                  # 5 modèles
    python -m src.train --tune           # + RandomizedSearchCV pour chacun
    python -m src.train --models XGBoost LightGBM
    python -m src.train --no-register    # sans Model Registry
"""
import argparse
import json
import shutil
import time

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config, data, evaluation as ev, pipeline as pl


def cross_validate_oof(pipe, X, y):
    """Validation croisée manuelle -> scores par fold + probas out-of-fold."""
    skf = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros(len(y))
    aucs, aps = [], []
    for tr, va in skf.split(X, y):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        aucs.append(roc_auc_score(y.iloc[va], p))
        aps.append(average_precision_score(y.iloc[va], p))
    return oof, aucs, aps


def train_one(name, estimator, X_train, X_test, y_train, y_test, tune, dataset):
    pipe = pl.make_pipeline(estimator)
    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.set_tags({"model_type": name, "run_type": "candidate", "dataset": "telco-churn"})
        mlflow.log_input(dataset, context="training")
        t0 = time.time()

        if tune and name in pl.SEARCH_SPACES:
            search = RandomizedSearchCV(
                pipe, pl.SEARCH_SPACES[name], n_iter=6, cv=3, scoring="roc_auc",
                random_state=config.RANDOM_STATE, n_jobs=1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            mlflow.log_metric("tuning_best_cv_roc_auc", search.best_score_)

        # --- paramètres -----------------------------------------------------
        params = {k: v for k, v in pipe.named_steps["model"].get_params().items()
                  if isinstance(v, (int, float, str, bool, type(None)))}
        mlflow.log_params(params)
        mlflow.log_params({"test_size": config.TEST_SIZE, "cv_folds": config.CV_FOLDS,
                           "random_state": config.RANDOM_STATE, "tuned": tune,
                           "n_features_raw": len(config.FEATURES)})

        # --- validation croisée sur le train -> choix du modèle + seuil -----
        oof, aucs, aps = cross_validate_oof(pipe, X_train, y_train)
        threshold = ev.best_threshold(y_train, oof)
        mlflow.log_metrics({
            "cv_roc_auc_mean": float(np.mean(aucs)), "cv_roc_auc_std": float(np.std(aucs)),
            "cv_pr_auc_mean": float(np.mean(aps)), "threshold": threshold})

        # --- entraînement final + évaluation sur le test --------------------
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = ev.compute_metrics(y_test, proba, threshold)
        mlflow.log_metrics(metrics)
        mlflow.log_metric("train_time_s", time.time() - t0)

        # --- artefacts ------------------------------------------------------
        for fig, fname in [(ev.plot_confusion(y_test, proba, threshold, name), "confusion_matrix.png"),
                           (ev.plot_roc_pr(y_test, proba, name), "roc_pr_curves.png")]:
            mlflow.log_figure(fig, fname); plt.close(fig)
        fi = ev.feature_importance(pipe)
        if fi is not None:
            fig = ev.plot_importance(fi, name)
            mlflow.log_figure(fig, "feature_importance.png"); plt.close(fig)
            mlflow.log_table(fi, "feature_importance.json")
        report = classification_report(
            y_test, (proba >= threshold).astype(int),
            target_names=["Reste", "Churn"], output_dict=True)
        mlflow.log_dict(report, "classification_report.json")

        # --- modèle (pipeline complet) avec signature + exemple ------------
        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        # cloudpickle : format classique, gère XGBoost/LightGBM dans un Pipeline
        mlflow.sklearn.log_model(pipe, name="model", signature=signature,
                                 input_example=X_train.head(3),
                                 serialization_format="cloudpickle")

        row = {"model": name, "run_id": run.info.run_id, "threshold": threshold,
               "cv_roc_auc_mean": float(np.mean(aucs)), "cv_roc_auc_std": float(np.std(aucs)),
               **metrics}
        print(f"  {name:<22} CV AUC={row['cv_roc_auc_mean']:.4f}  "
              f"test AUC={metrics['test_roc_auc']:.4f}  F1={metrics['test_f1']:.4f}  "
              f"recall={metrics['test_recall']:.4f}  ({time.time()-t0:.0f}s)")
        return row, pipe


def register_champion(best: dict, pipe):
    """Model Registry : version + alias 'champion' + tags (méthode MLflow 3)."""
    client = MlflowClient()
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", config.REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS, mv.version)
    for k, v in {"model_type": best["model"], "threshold": f"{best['threshold']:.2f}",
                 "test_roc_auc": f"{best['test_roc_auc']:.4f}", "test_f1": f"{best['test_f1']:.4f}",
                 "validated_by": "pipeline_train.py"}.items():
        client.set_model_version_tag(config.REGISTERED_MODEL_NAME, mv.version, k, v)
    client.update_registered_model(
        config.REGISTERED_MODEL_NAME,
        description="Prédiction du churn client (Telco). Pipeline sklearn complet.")
    print(f"  Modèle enregistré : {config.REGISTERED_MODEL_NAME} v{mv.version} "
          f"(alias '{config.CHAMPION_ALIAS}')")

    # Copie portable (utile pour Docker / déploiement sans base MLflow)
    # save_model refuse un dossier non vide : on remplace l'export précédent
    shutil.rmtree(config.EXPORT_DIR, ignore_errors=True)
    mlflow.sklearn.save_model(pipe, str(config.EXPORT_DIR), serialization_format="cloudpickle",
                              signature=mlflow.models.get_model_info(
                                  f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}").signature)
    (config.EXPORT_DIR / "threshold.json").write_text(
        json.dumps({"threshold": best["threshold"], "model_type": best["model"]}))
    return mv.version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="RandomizedSearchCV par modèle")
    ap.add_argument("--models", nargs="*", help="sous-ensemble de modèles")
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()

    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    df = data.load_clean()
    X_train, X_test, y_train, y_test = data.get_split(df)
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    models = pl.get_models(spw)
    if args.models:
        models = {k: v for k, v in models.items() if k in args.models}
    dataset = mlflow.data.from_pandas(df, source=str(config.DATA_PATH), name="telco-churn",
                                      targets=config.TARGET)

    print(f"Train={X_train.shape} Test={X_test.shape} churn={y_train.mean():.1%}")
    rows, fitted = [], {}
    with mlflow.start_run(run_name="comparison-" + time.strftime("%Y%m%d-%H%M%S")) as parent:
        mlflow.set_tag("run_type", "comparison")
        for name, est in models.items():
            row, pipe = train_one(name, est, X_train, X_test, y_train, y_test, args.tune, dataset)
            rows.append(row); fitted[name] = pipe

        results = pd.DataFrame(rows).sort_values(config.SELECTION_METRIC, ascending=False)
        config.REPORTS_DIR.mkdir(exist_ok=True)
        results.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
        mlflow.log_table(results, "model_comparison.json")
        mlflow.log_artifact(str(config.REPORTS_DIR / "model_comparison.csv"))
        fig = ev.plot_comparison(results); mlflow.log_figure(fig, "model_comparison.png")
        fig.savefig(config.REPORTS_DIR / "model_comparison.png", dpi=130); plt.close(fig)

        best = results.iloc[0].to_dict()
        mlflow.set_tags({"champion": best["model"], "selection_metric": config.SELECTION_METRIC})
        print(f"\nChampion (selon {config.SELECTION_METRIC}) : {best['model']}")
        if not args.no_register:
            register_champion(best, fitted[best["model"]])
    print("\nVisualiser : mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
