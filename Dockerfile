# Image de l'application Streamlit (modèle champion embarqué via exported_model/)
FROM python:3.12-slim
# libgomp1 : requis par XGBoost / LightGBM sur image slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY data ./data
COPY exported_model ./exported_model
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
