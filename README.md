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

## 2. Consommer l'API
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"x":108,"y":40,"defs_in_cone":0}'
# {"xg":0.2555,"big_chance":true,"threshold":0.17}
```
Python : voir `client_example.py`. JavaScript :
```js
const r = await fetch(API + "/predict", {method: "POST",
  headers: {"Content-Type": "application/json"}, body: JSON.stringify({x: 108, y: 40})});
console.log(await r.json());
```

## 3. Déployer gratuitement (3 options)

### Option A : Streamlit Community Cloud (la plus simple, l'app seule)
1. Crée un dépôt **GitHub** et pousse tous les fichiers (y compris `model.joblib`, `metadata.json`, `requirements.txt`).
2. Va sur share.streamlit.io, connecte GitHub, choisis le dépôt, fichier principal : `app.py`, puis **Deploy**.
3. Tu obtiens un lien public. L'app charge `model.joblib` directement (pas d'API nécessaire).

### Option B : l'API sur Render (ou Hugging Face Spaces / Fly.io)
1. Même dépôt GitHub. Sur Render : **New > Web Service**, choisis le dépôt, environnement **Docker**.
2. Health check path : `/health`. Une fois déployée : `https://ton-api.onrender.com/docs`.
3. Pour que l'app Streamlit utilise cette API, ajoute dans Streamlit Cloud (Settings > Secrets) :
   ```toml
   API_URL = "https://ton-api.onrender.com"
   ```
   L'app bascule toute seule en **mode API** (le bandeau en haut l'indique).

Remarque : les offres gratuites mettent le service en veille après inactivité, la 1ère requête peut prendre
quelques dizaines de secondes. Vérifie les conditions actuelles de chaque plateforme.

### Option C : Hugging Face Spaces
Crée un Space de type *Streamlit* (ou *Docker* pour l'API) et envoie les mêmes fichiers.

## 4. Points à citer à l'oral (déploiement)
- **Séparation entraînement / inférence** : on sauvegarde le pipeline entier (prétraitement + modèle) avec `joblib`.
- **Même code de features** à l'entraînement et en production (`xg_core.py`).
- **Validation des entrées** par pydantic : une valeur absurde (x=500) est refusée avec une erreur 422.
- **Modèle chargé une seule fois** au démarrage de l'API, pas à chaque requête.
- **Versions figées** (`scikit-learn==1.9.1`) car un pickle n'est pas garanti compatible entre versions.
- **Modèle final réentraîné sur toutes les données** après l'évaluation honnête sur le test.
- **Suivi en production** : surveiller la dérive (distribution des tirs, xG moyen vs buts réels) et réentraîner.
- **Limites** : données de Coupe du monde seulement, pas d'info sur le joueur ni le gardien.
