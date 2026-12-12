"""Métriques et graphiques d'évaluation (classification déséquilibrée)."""
import matplotlib
matplotlib.use("Agg")  # pas d'écran nécessaire (serveur / Docker)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def best_threshold(y_true, proba) -> float:
    """Seuil qui maximise le F1 (à appeler sur des probabilités OUT-OF-FOLD
    du train, jamais sur le test)."""
    grid = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def compute_metrics(y_true, proba, threshold: float, prefix: str = "test_") -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        f"{prefix}accuracy": accuracy_score(y_true, pred),
        f"{prefix}precision": precision_score(y_true, pred, zero_division=0),
        f"{prefix}recall": recall_score(y_true, pred),
        f"{prefix}f1": f1_score(y_true, pred),
        f"{prefix}roc_auc": roc_auc_score(y_true, proba),
        f"{prefix}pr_auc": average_precision_score(y_true, proba),
    }


def plot_confusion(y_true, proba, threshold, title):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (proba >= threshold).astype(int), display_labels=["Reste", "Churn"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{title}\n(seuil = {threshold:.2f})")
    fig.tight_layout()
    return fig


def plot_roc_pr(y_true, proba, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_true, proba, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[0].set_title(f"ROC — {title}")
    PrecisionRecallDisplay.from_predictions(y_true, proba, ax=axes[1])
    axes[1].axhline(np.mean(y_true), color="k", ls="--", alpha=.4, label="hasard")
    axes[1].set_title(f"Précision-Rappel — {title}")
    axes[1].legend()
    fig.tight_layout()
    return fig


def feature_importance(pipe) -> pd.DataFrame | None:
    """Importance native (coefficients ou arbres) mappée sur les noms de colonnes."""
    model = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        return None
    return (pd.DataFrame({"feature": names, "importance": values})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(fi: pd.DataFrame, title: str, top: int = 15):
    fig, ax = plt.subplots(figsize=(7, 5))
    top_df = fi.head(top).iloc[::-1]
    ax.barh(top_df["feature"], top_df["importance"], color="#4e79a7")
    ax.set_title(f"Top {top} variables — {title}")
    fig.tight_layout()
    return fig


def plot_comparison(df: pd.DataFrame):
    metrics = ["test_roc_auc", "test_pr_auc", "test_f1", "test_recall", "test_precision"]
    ax = df.set_index("model")[metrics].plot.bar(figsize=(10, 5), rot=20, width=.8)
    ax.set_ylim(0, 1)
    ax.set_title("Comparaison des modèles (jeu de test)")
    ax.legend(loc="lower right", ncol=3)
    fig = ax.get_figure()
    fig.tight_layout()
    return fig
