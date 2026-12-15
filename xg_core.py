# -*- coding: utf-8 -*-
"""
xg_core.py : code PARTAGÉ entre l'entraînement, l'API et l'application.
Règle d'or du déploiement : les variables doivent être calculées EXACTEMENT
de la même façon à l'entraînement et en production (sinon "training/serving skew").
"""
import json
import os
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
META_PATH = os.path.join(HERE, "metadata.json")

GOAL_Y = 40                      # centre du but (terrain StatsBomb 120 x 80, but en x = 120)

# Variables du modèle (mêmes que dans le notebook)
NUM_FEATURES = ["x", "y", "distance", "angle", "dist_x_angle",
                "under_pressure", "first_time", "one_on_one",
                "defs_in_cone", "gk_in_cone"]
CAT_FEATURES = ["body_part", "shot_type", "technique", "play_pattern"]
RAW_FIELDS = ["x", "y", "body_part", "shot_type", "technique", "play_pattern",
              "under_pressure", "first_time", "one_on_one", "defs_in_cone", "gk_in_cone"]


def distance_to_goal(x, y):
    """Distance au centre du but (yards)."""
    return np.sqrt((120 - np.asarray(x, float)) ** 2 + (np.asarray(y, float) - GOAL_Y) ** 2)


def shot_angle(x, y):
    """Angle (radians) sous lequel le tireur voit le but."""
    dx = 120 - np.asarray(x, float)
    a = np.arctan2(8 * dx, dx ** 2 + (np.asarray(y, float) - GOAL_Y) ** 2 - 16)
    return np.where(a < 0, a + np.pi, a)


def add_geometry(df):
    """Ajoute distance, angle et interaction à partir de x, y."""
    df = df.copy()
    df["distance"] = distance_to_goal(df["x"], df["y"])
    df["angle"] = shot_angle(df["x"], df["y"])
    df["dist_x_angle"] = df["distance"] * df["angle"]
    return df


def make_features(raw):
    """raw : DataFrame avec RAW_FIELDS  ->  DataFrame prêt pour le pipeline."""
    df = add_geometry(pd.DataFrame(raw))
    return df[NUM_FEATURES + CAT_FEATURES]


def load_model():
    """Charge le pipeline entraîné + les métadonnées (catégories, seuil, métriques)."""
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def predict_xg(model, raw):
    """Retourne un tableau de probabilités de but (xG)."""
    return model.predict_proba(make_features(raw))[:, 1]
