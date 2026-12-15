# Image pour l'API (Render, Hugging Face Spaces, Fly.io, un VPS...)
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY xg_core.py api.py app.py model.joblib metadata.json ./
EXPOSE 8000
# $PORT est fourni par certaines plateformes (Render) ; 8000 par défaut
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
