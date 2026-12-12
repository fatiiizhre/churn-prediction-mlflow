"""Configuration centrale du projet (un seul endroit à modifier)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "TelecomCustomerChurn.csv"
EXPORT_DIR = ROOT / "exported_model"          # copie portable du modèle champion
REPORTS_DIR = ROOT / "reports"

# --- MLflow -----------------------------------------------------------------
# Backend store : base SQLite (paramètres, métriques, runs, registre de modèles)
# Artifact store : dossier local ./mlruns (graphiques, modèles, rapports)
# Chemin absolu -> fonctionne quel que soit le dossier d'où l'on lance le code.
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "churn-telco"
AUTOLOG_EXPERIMENT_NAME = "churn-telco-autolog-demo"
REGISTERED_MODEL_NAME = "churn-classifier"
CHAMPION_ALIAS = "champion"

# --- Données ----------------------------------------------------------------
TARGET = "Churn"
ID_COL = "customerID"
NUMERIC_FEATURES = ["Tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --- Reproductibilité -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Métrique de sélection du champion (calculée en validation croisée sur le
# TRAIN uniquement : le test n'est jamais utilisé pour choisir le modèle).
SELECTION_METRIC = "cv_roc_auc_mean"
