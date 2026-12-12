# Prédiction du churn client (Telco) — suivi et cycle de vie avec MLflow

EST Tétouan · IDBI S5 · Module Statistiques et Machine Learning pour la Data

## 1. Problématique
Un opérateur télécom perd ~27 % de ses clients. Objectif : **prédire quels clients vont partir**
pour cibler les actions de rétention. Classification binaire déséquilibrée (73 % / 27 %), donc
l'accuracy seule est trompeuse : on suit **ROC-AUC, PR-AUC, Recall, Precision, F1**.

**Dataset** : Telco Customer Churn (IBM / Kaggle), 7 043 clients × 21 colonnes
(`data/TelecomCustomerChurn.csv`).

## 2. Structure
```
src/config.py        paramètres centraux (seed, split, noms MLflow)
src/data.py          nettoyage déterministe + split stratifié (random_state=42)
src/pipeline.py      Pipeline sklearn : prétraitement + 5 modèles
src/evaluation.py    métriques, seuil optimal, graphiques
src/train.py         entraînement + suivi MLflow + Model Registry
src/train_autolog.py démo mlflow.autolog() (comparaison manuel / auto)
src/predict.py       charge le modèle « champion » et prédit
app/streamlit_app.py dashboard + prédiction + MLflow + explicabilité
tests/               tests pytest
```

## 3. Installation et exécution
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # 1. entraîne 5 modèles, enregistre le champion  (~40 s)
python -m src.train --tune           #    variante avec RandomizedSearchCV
python -m src.train_autolog          # 2. démo autolog
mlflow ui --backend-store-uri sqlite:///mlflow.db     # 3. interface MLflow  → http://localhost:5000
python -m src.predict                # 4. charge le modèle enregistré et prédit
streamlit run app/streamlit_app.py   # 5. application                        → http://localhost:8501
python -m pytest -q                  # tests
```
Docker (optionnel) : `docker compose run --rm train` puis `docker compose up --build`.

## 4. Guide MLflow — correspondance avec l'énoncé
| Concept | Définition simple | Où dans le projet |
|---|---|---|
| **Experiment** | Dossier regroupant les essais d'un même problème | `churn-telco` (`set_experiment`) |
| **Run** | Un essai : paramètres + métriques + artefacts + modèle | 1 run par modèle, imbriqués sous un run « comparison » |
| `log_param(s)` | Réglages utilisés (hyper-paramètres, seed) | `train.py` → `mlflow.log_params` |
| `log_metric(s)` | Résultats chiffrés | `cv_roc_auc_mean`, `test_f1`, `test_recall`… |
| `log_artifact` / `log_figure` | Fichiers : graphiques, rapports | matrice de confusion, ROC/PR, importance des variables |
| **Backend store** | Base qui stocke params/métriques/runs | `mlflow.db` (SQLite) |
| **Artifact store** | Dossier qui stocke les fichiers lourds | `mlruns/` |
| **Tracking server / UI** | Interface web de consultation | `mlflow ui` |
| **Signature** | Schéma d'entrée/sortie du modèle | `infer_signature` + `input_example` |
| **Model Registry** | Catalogue versionné des modèles | `churn-classifier`, versions + tags |
| **Alias** | Étiquette mobile sur une version | `champion` (remplace les *Stages*, dépréciés en MLflow 3) |

Pourquoi un `Pipeline` complet ? Le scaler, l'encodage et le modèle sont sauvegardés **ensemble** :
plus de `scaler.joblib` séparé, donc aucun risque d'incohérence entre entraînement et production.

## 5. Choix méthodologiques (anti-fuite de données)
- Nettoyage déterministe avant split ; imputation, scaling et one-hot **appris sur le train uniquement** (dans le Pipeline).
- Split stratifié 80/20, `random_state=42`. Validation croisée 5 folds **sur le train**.
- **Le champion est choisi sur le ROC-AUC en validation croisée**, jamais sur le test.
- **Seuil de décision** optimisé (F1) sur les probabilités out-of-fold du train, puis appliqué au test.
- Déséquilibre traité par `class_weight='balanced'` / `scale_pos_weight`.

## 6. Résultats (jeu de test, 1 409 clients)
| Modèle | CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **XGBoost (champion)** | 0.846 | 0.843 | 0.660 | 0.545 | 0.733 | 0.625 |
| LogisticRegression | 0.845 | 0.840 | 0.629 | 0.529 | 0.762 | 0.624 |
| HistGradientBoosting | 0.842 | 0.838 | 0.653 | 0.498 | 0.824 | 0.621 |
| RandomForest | 0.842 | 0.839 | 0.639 | 0.511 | 0.805 | 0.625 |
| LightGBM | 0.841 | 0.838 | 0.652 | 0.561 | 0.684 | 0.617 |

Les écarts entre modèles sont **inférieurs à l'écart-type de la validation croisée (~0,01)** :
aucun n'est significativement meilleur. XGBoost est retenu pour son meilleur ROC-AUC en CV et son PR-AUC ;
la régression logistique reste une alternative simple et explicable. Des résultats légèrement différents
sont normaux selon la machine et les versions.

## 7. Limites
- Données statiques (pas de dimension temporelle) ; pas de coût réel d'acquisition/rétention pour calibrer le seuil.
- `mlflow.db` enregistre des chemins absolus : ne le copiez pas d'une machine à l'autre, réentraînez (40 s).
  Le dossier `exported_model/` est, lui, portable (utilisé par Docker).
