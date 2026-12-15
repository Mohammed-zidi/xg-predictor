# -*- coding: utf-8 -*-
"""
api.py : API REST (FastAPI) qui expose le modèle xG.
Lancer :  uvicorn api:app --reload        puis ouvrir  http://127.0.0.1:8000/docs
"""
from typing import List, Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import xg_core as core

# Le modèle est chargé UNE SEULE FOIS au démarrage (pas à chaque requête)
model, meta = core.load_model()
THRESHOLD = meta["threshold_big_chance"]

app = FastAPI(title="xG Prediction API",
              description="Probabilité qu'un tir de football soit un but (modèle StatsBomb Open Data).",
              version="1.0.0")


class Shot(BaseModel):
    """Un tir. La VALIDATION des entrées est automatique (pydantic)."""
    x: float = Field(..., ge=0, le=120, description="Position longueur (0-120), le but adverse est en x=120", examples=[108])
    y: float = Field(..., ge=0, le=80, description="Position largeur (0-80), centre = 40", examples=[40])
    body_part: Literal["Right Foot", "Left Foot", "Head", "Other"] = "Right Foot"
    shot_type: Literal["Open Play", "Free Kick", "Penalty", "Corner"] = "Open Play"
    technique: Literal["Normal", "Volley", "Half Volley", "Lob", "Overhead Kick",
                       "Diving Header", "Backheel"] = "Normal"
    play_pattern: str = "Regular Play"
    under_pressure: int = Field(0, ge=0, le=1)
    first_time: int = Field(0, ge=0, le=1)
    one_on_one: int = Field(0, ge=0, le=1)
    defs_in_cone: int = Field(0, ge=0, le=11, description="Défenseurs entre le tireur et le but")
    gk_in_cone: int = Field(1, ge=0, le=1, description="Le gardien est-il dans le cône de tir ?")


class Prediction(BaseModel):
    xg: float
    big_chance: bool
    threshold: float


def to_prediction(p: float) -> Prediction:
    return Prediction(xg=round(float(p), 4), big_chance=bool(p >= THRESHOLD), threshold=THRESHOLD)


@app.get("/health")
def health():
    """Utilisé par les plateformes d'hébergement pour savoir si l'API est vivante."""
    return {"status": "ok", "model": meta["model"], "metrics": meta["metrics"]}


@app.post("/predict", response_model=Prediction)
def predict(shot: Shot):
    p = core.predict_xg(model, pd.DataFrame([shot.model_dump()]))[0]
    return to_prediction(p)


@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(shots: List[Shot]):
    """Plusieurs tirs d'un coup (plus rapide qu'une requête par tir)."""
    ps = core.predict_xg(model, pd.DataFrame([s.model_dump() for s in shots]))
    return [to_prediction(p) for p in ps]
