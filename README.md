# Prédiction du churn client avec MLflow et Streamlit

Ce projet prédit quels clients d'un opérateur télécom risquent de partir, afin de cibler les actions de rétention.

Données : Telco Customer Churn, 7 043 clients, dont environ 26,5 % de départs.

## Ce que fait le projet
- Analyse exploratoire et nettoyage des données (notebooks)
- Comparaison de 5 modèles : régression logistique, Random Forest, HistGradientBoosting, XGBoost et LightGBM
- Suivi des expériences et registre des modèles avec MLflow
- Application Streamlit : dashboard, prédiction individuelle ou par fichier CSV, explicabilité

## Résultats
XGBoost est retenu : ROC-AUC de 0,846 en validation croisée et 0,842 sur le test, recall de 0,735, F1 de 0,626.
Les écarts entre les 5 modèles restent très faibles.

## Technologies
Python 3.12, pandas, scikit-learn, XGBoost, LightGBM, MLflow, Streamlit, Plotly.

## Lancer le projet
    pip install -r requirements.txt
    python -m src.train
    streamlit run app/streamlit_app.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

## Auteur
Fatima Zahra Najih, filière IDBI, EST Tétouan
