"""Application Churn : dashboard + prédiction + suivi MLflow + explicabilité.

Lancer :  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlflow import MlflowClient
from sklearn.inspection import permutation_importance

from src import config, data
from src.predict import load_champion, predict_df

st.set_page_config(page_title="Churn Telco", page_icon="📉", layout="wide")
COLORS = {"Churn": "#e15759", "Reste": "#4e79a7"}


# --------------------------------------------------------------------------
# Chargements (mis en cache)
# --------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_champion()


@st.cache_data
def get_data() -> pd.DataFrame:
    df = data.load_clean()
    df["Statut"] = df[config.TARGET].map({1: "Churn", 0: "Reste"})
    return df


@st.cache_data
def score_all(_model, threshold: float) -> pd.DataFrame:
    raw = data.load_raw()
    return predict_df(raw, _model, threshold)


@st.cache_data
def get_permutation_importance(_model) -> pd.DataFrame:
    _, X_test, _, y_test = data.get_split()
    r = permutation_importance(_model, X_test, y_test, scoring="roc_auc",
                               n_repeats=5, random_state=config.RANDOM_STATE)
    return (pd.DataFrame({"variable": X_test.columns, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=True))


@st.cache_data(ttl=30)
def get_runs() -> pd.DataFrame:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        return pd.DataFrame()
    runs = mlflow.search_runs([exp.experiment_id], filter_string="tags.run_type = 'candidate'")
    return runs.sort_values("start_time", ascending=False)


try:
    model, THRESHOLD, INFO = get_model()
    MODEL_OK = True
except Exception as exc:
    MODEL_OK, INFO = False, {}
    st.error(f"Modèle indisponible : {exc}")

df = get_data()

# --------------------------------------------------------------------------
# Barre latérale
# --------------------------------------------------------------------------
st.sidebar.title("📉 Churn Telco")
if MODEL_OK:
    st.sidebar.success(f"Modèle : **{INFO.get('model_type', '?')}**\n\n"
                       f"Source : {INFO.get('source')} · v{INFO.get('version', '-')}\n\n"
                       f"Seuil de décision : **{THRESHOLD:.2f}**")
st.sidebar.markdown("### Filtres du dashboard")
f_contract = st.sidebar.multiselect("Contrat", df["Contract"].unique(), df["Contract"].unique())
f_internet = st.sidebar.multiselect("Internet", df["InternetService"].unique(), df["InternetService"].unique())
f_tenure = st.sidebar.slider("Ancienneté (mois)", 0, int(df["Tenure"].max()), (0, int(df["Tenure"].max())))
dff = df[df["Contract"].isin(f_contract) & df["InternetService"].isin(f_internet)
         & df["Tenure"].between(*f_tenure)]

tab_dash, tab_pred, tab_batch, tab_mlflow, tab_explain = st.tabs(
    ["📊 Dashboard", "🔮 Prédiction client", "📁 Prédiction par lot",
     "🧪 Expériences MLflow", "🧠 Explicabilité"])

# --------------------------------------------------------------------------
# 1. Dashboard
# --------------------------------------------------------------------------
with tab_dash:
    if dff.empty:
        st.warning("Aucun client ne correspond aux filtres.")
    else:
        churned = dff[dff[config.TARGET] == 1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clients", f"{len(dff):,}")
        c2.metric("Taux de churn", f"{dff[config.TARGET].mean():.1%}")
        c3.metric("Facture mensuelle moyenne", f"{dff['MonthlyCharges'].mean():.1f} $")
        c4.metric("Revenu mensuel perdu (churn)", f"{churned['MonthlyCharges'].sum():,.0f} $")

        def churn_rate_bar(col, title):
            g = dff.groupby(col)[config.TARGET].mean().mul(100).reset_index()
            fig = px.bar(g, x=col, y=config.TARGET, text_auto=".1f", title=title,
                         labels={config.TARGET: "Taux de churn (%)"}, template="plotly_white")
            fig.update_traces(marker_color=COLORS["Churn"])
            return fig

        a, b, c = st.columns(3)
        a.plotly_chart(churn_rate_bar("Contract", "Churn par type de contrat"), width="stretch")
        b.plotly_chart(churn_rate_bar("InternetService", "Churn par service Internet"), width="stretch")
        c.plotly_chart(churn_rate_bar("PaymentMethod", "Churn par moyen de paiement"), width="stretch")

        d, e = st.columns(2)
        d.plotly_chart(px.histogram(dff, x="Tenure", color="Statut", barmode="overlay", nbins=36,
                                    opacity=.7, color_discrete_map=COLORS, template="plotly_white",
                                    title="Ancienneté : les nouveaux clients partent le plus"),
                       width="stretch")
        e.plotly_chart(px.box(dff, x="Statut", y="MonthlyCharges", color="Statut",
                              color_discrete_map=COLORS, template="plotly_white",
                              title="Facture mensuelle selon le statut"), width="stretch")

        if MODEL_OK:
            st.subheader("🚨 Clients actifs les plus à risque")
            scored = score_all(model, THRESHOLD)
            top = (scored[(scored["Churn"] == "No") & scored.index.isin(dff.index)]
                   .nlargest(15, "churn_proba")[["customerID", "Contract", "InternetService",
                                                  "Tenure", "MonthlyCharges", "churn_proba"]])
            st.caption("Clients encore abonnés, triés par probabilité de départ — cible prioritaire "
                       "des campagnes de rétention (scores calculés sur les données historiques).")
            st.dataframe(top, width="stretch", hide_index=True,
                         column_config={"churn_proba": st.column_config.ProgressColumn(
                             "Risque de churn", min_value=0, max_value=1, format="%.0f%%")})

# --------------------------------------------------------------------------
# 2. Prédiction individuelle
# --------------------------------------------------------------------------
def recommendations(row: dict) -> list[str]:
    tips = []
    if row["Contract"] == "Monthly":
        tips.append("Proposer un contrat 1 an avec remise (le contrat mensuel concentre le churn).")
    if row["InternetService"] == "Fiber optic" and row["TechSupport"] == "No":
        tips.append("Offrir 3 mois de support technique (fibre sans support = risque élevé).")
    if row["PaymentMethod"] == "Manual":
        tips.append("Inciter au prélèvement automatique.")
    if row["Tenure"] < 12:
        tips.append("Client récent : appel d'accueil et suivi à 3 mois.")
    return tips or ["Aucune action prioritaire : profil plutôt stable."]


with tab_pred:
    if not MODEL_OK:
        st.stop()
    st.subheader("Simuler un client")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Genre", ["Female", "Male"])
        senior = st.selectbox("Senior", ["No", "Yes"])
        partner = st.selectbox("En couple", ["No", "Yes"])
        dependents = st.selectbox("Personnes à charge", ["No", "Yes"])
        tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
    with col2:
        phone = st.selectbox("Service téléphonique", ["Yes", "No"])
        lines = st.selectbox("Lignes multiples", ["No", "Yes"]) if phone == "Yes" else "No phone service"
        internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
        monthly = st.number_input("Facture mensuelle ($)", 15.0, 130.0, 70.0, 0.5)
        contract = st.selectbox("Contrat", ["Monthly", "One year", "Two year"])
    with col3:
        if internet != "No":
            o_sec, o_bak, dev, tech, tv, mov = (st.selectbox(l, ["No", "Yes"]) for l in
                ["Sécurité en ligne", "Sauvegarde en ligne", "Protection appareil",
                 "Support technique", "Streaming TV", "Streaming films"])
        else:
            o_sec = o_bak = dev = tech = tv = mov = "No internet service"
            st.info("Pas d'Internet : options désactivées.")
        paperless = st.selectbox("Facture dématérialisée", ["Yes", "No"])
        payment = st.selectbox("Paiement", ["Manual", "Bank transfer (automatic)",
                                            "Credit card (automatic)"])

    row = {"Gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
           "Tenure": float(tenure), "PhoneService": phone, "MultipleLines": lines,
           "InternetService": internet, "OnlineSecurity": o_sec, "OnlineBackup": o_bak,
           "DeviceProtection": dev, "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": mov,
           "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
           "MonthlyCharges": float(monthly), "TotalCharges": float(monthly * tenure)}

    proba = float(model.predict_proba(pd.DataFrame([row])[config.FEATURES])[0, 1])
    level = "ÉLEVÉ" if proba >= THRESHOLD else ("MOYEN" if proba >= THRESHOLD * 0.6 else "FAIBLE")
    g, r = st.columns([1, 1])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100, number={"suffix": " %"},
        title={"text": f"Probabilité de churn — risque {level}"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
               "steps": [{"range": [0, THRESHOLD * 60], "color": "#8fd19e"},
                         {"range": [THRESHOLD * 60, THRESHOLD * 100], "color": "#f2c14e"},
                         {"range": [THRESHOLD * 100, 100], "color": "#e15759"}],
               "threshold": {"line": {"color": "black", "width": 4}, "value": THRESHOLD * 100}}))
    fig.update_layout(height=300, margin=dict(t=60, b=0))
    g.plotly_chart(fig, width="stretch")
    r.markdown("#### Actions de rétention suggérées")
    for t in recommendations(row):
        r.markdown(f"- {t}")
    r.caption("Règles métier indicatives basées sur l'EDA, pas des effets causaux prouvés.")

# --------------------------------------------------------------------------
# 3. Prédiction par lot
# --------------------------------------------------------------------------
with tab_batch:
    st.subheader("Scorer un fichier CSV de clients")
    st.caption("Mêmes colonnes que le dataset d'origine (customerID, Gender, SeniorCitizen, …, TotalCharges).")
    sample = data.load_raw().drop(columns=["Churn"]).head(20)
    st.download_button("Télécharger un modèle de fichier", sample.to_csv(index=False),
                       "exemple_clients.csv", "text/csv")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up and MODEL_OK:
        try:
            batch = pd.read_csv(up)
            missing = [c for c in config.FEATURES if c not in batch.columns]
            if missing:
                st.error(f"Colonnes manquantes : {missing}")
            else:
                res = predict_df(batch, model, THRESHOLD).sort_values("churn_proba", ascending=False)
                m1, m2 = st.columns(2)
                m1.metric("Clients scorés", len(res))
                m2.metric("Prédits en churn", f"{int(res['churn_pred'].sum())} "
                                              f"({res['churn_pred'].mean():.1%})")
                st.dataframe(res, width="stretch", hide_index=True)
                st.download_button("Télécharger les résultats", res.to_csv(index=False),
                                   "predictions_churn.csv", "text/csv")
        except Exception as exc:
            st.error(f"Fichier invalide : {exc}")

# --------------------------------------------------------------------------
# 4. Expériences MLflow
# --------------------------------------------------------------------------
with tab_mlflow:
    st.subheader("Comparaison des modèles suivis par MLflow")
    try:
        runs = get_runs()
    except Exception as exc:
        runs = pd.DataFrame(); st.warning(f"MLflow inaccessible : {exc}")
    if runs.empty:
        st.info("Aucun run trouvé. Lancez `python -m src.train`.")
    else:
        latest = runs.drop_duplicates("tags.model_type")
        cols = {"tags.model_type": "Modèle", "metrics.cv_roc_auc_mean": "CV ROC-AUC",
                "metrics.test_roc_auc": "Test ROC-AUC", "metrics.test_pr_auc": "Test PR-AUC",
                "metrics.test_f1": "F1", "metrics.test_recall": "Recall",
                "metrics.test_precision": "Precision", "metrics.test_accuracy": "Accuracy",
                "metrics.threshold": "Seuil", "metrics.train_time_s": "Temps (s)", "run_id": "run_id"}
        tbl = latest[list(cols)].rename(columns=cols).sort_values("CV ROC-AUC", ascending=False)
        st.dataframe(tbl.round(4), width="stretch", hide_index=True)
        metric = st.selectbox("Métrique à comparer", ["Test ROC-AUC", "Test PR-AUC", "F1", "Recall",
                                                      "Precision", "Accuracy", "CV ROC-AUC"])
        st.plotly_chart(px.bar(tbl, x="Modèle", y=metric, text_auto=".3f", template="plotly_white",
                               color="Modèle"), width="stretch")

        st.markdown("#### Artefacts d'un run")
        choice = st.selectbox("Modèle", tbl["Modèle"])
        rid = tbl.loc[tbl["Modèle"] == choice, "run_id"].iloc[0]
        ca, cb = st.columns(2)
        try:
            for fname, colw in [("confusion_matrix.png", ca), ("roc_pr_curves.png", cb)]:
                p = mlflow.artifacts.download_artifacts(run_id=rid, artifact_path=fname)
                colw.image(p)
        except Exception as exc:
            st.warning(f"Artefacts indisponibles : {exc}")

        st.markdown("#### Model Registry")
        try:
            client = MlflowClient(config.TRACKING_URI)
            vs = client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'")
            st.dataframe(pd.DataFrame([{"version": v.version, "alias": ", ".join(v.aliases),
                                        "run_id": v.run_id, **v.tags} for v in vs]),
                         width="stretch", hide_index=True)
        except Exception as exc:
            st.warning(f"Registre indisponible : {exc}")
    st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db", language="bash")

# --------------------------------------------------------------------------
# 5. Explicabilité
# --------------------------------------------------------------------------
with tab_explain:
    if MODEL_OK:
        st.subheader("Quelles variables influencent le plus la prédiction ?")
        st.caption("Importance par permutation sur le jeu de test : baisse du ROC-AUC quand la variable "
                   "est mélangée. Calculée sur les variables d'origine (pas sur les colonnes encodées).")
        with st.spinner("Calcul…"):
            imp = get_permutation_importance(model)
        st.plotly_chart(px.bar(imp, x="importance", y="variable", error_x="std", orientation="h",
                               template="plotly_white", height=550), width="stretch")
