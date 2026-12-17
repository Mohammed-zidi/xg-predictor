# ⚽ xG Predictor : déploiement

Modèle de **Football Shot Success Prediction (xG)** déployé en 2 parties :

| Fichier | Rôle |
|---|---|
| `train_model.py` | Entraîne le modèle et crée `model.joblib` + `metadata.json` |
| `xg_core.py` | Calcul des variables, partagé par tout (évite le *training/serving skew*) |
| `api.py` | **API REST** (FastAPI) : `/predict`, `/predict_batch`, `/health`, doc auto sur `/docs` |
| `app.py` | **Application web** (Streamlit) qui consomme le modèle |
| `Dockerfile`, `docker-compose.yml` | Packaging pour héberger n'importe où |

## 1. Lancer en local
```bash
pip install -r requirements.txt
python train_model.py              # (optionnel : model.joblib est déjà fourni)
uvicorn api:app --reload           # API  -> http://127.0.0.1:8000/docs
streamlit run app.py               # App  -> http://localhost:8501
```
Avec Docker : `docker compose up --build` (API :8000 + app :8501).

## deploimenet 
url = https://mapredictor.streamlit.app/
