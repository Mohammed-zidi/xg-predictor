# -*- coding: utf-8 -*-
"""
train_model.py : entraîne le modèle xG final et le SAUVEGARDE (model.joblib).
Lancer :  python train_model.py
"""
import os, json, requests
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.base import clone

import xg_core as core

SEED = 42
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = os.path.join(core.HERE, "statsbomb_cache")
os.makedirs(CACHE, exist_ok=True)
COMPETITIONS = [(43, 3), (43, 106)]          # Coupe du monde 2018 et 2022


def get_json(url, name):
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    r = requests.get(url, timeout=60); r.raise_for_status()
    open(path, "w", encoding="utf-8").write(r.text)
    return r.json()


def in_triangle(p, a, b, c):
    def sign(p1, p2, p3):
        return (p1[0]-p3[0])*(p2[1]-p3[1]) - (p2[0]-p3[0])*(p1[1]-p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))


def freeze_features(shooter, ff):
    """Nombre de défenseurs dans le cône de tir + gardien dans le cône."""
    if not isinstance(ff, list):
        return np.nan, np.nan
    a, b = (120, 36), (120, 44)
    n_def, gk = 0, 0
    for p in ff:
        if p["teammate"]:
            continue
        inside = in_triangle(p["location"], shooter, a, b)
        if p["position"]["name"] == "Goalkeeper":
            gk = int(inside)
        elif inside:
            n_def += 1
    return n_def, gk


def load_shots():
    ids = []
    for comp, season in COMPETITIONS:
        ids += [m["match_id"] for m in get_json(f"{BASE}/matches/{comp}/{season}.json", f"m_{comp}_{season}.json")]

    def one(mid):
        rows = []
        for e in get_json(f"{BASE}/events/{mid}.json", f"e_{mid}.json"):
            if e["type"]["name"] != "Shot":
                continue
            s = e["shot"]
            d, g = freeze_features(tuple(e["location"]), s.get("freeze_frame"))
            rows.append({"match_id": mid, "x": e["location"][0], "y": e["location"][1],
                         "body_part": s["body_part"]["name"], "shot_type": s["type"]["name"],
                         "technique": s["technique"]["name"], "play_pattern": e["play_pattern"]["name"],
                         "under_pressure": int(e.get("under_pressure", False)),
                         "first_time": int(s.get("first_time", False)),
                         "one_on_one": int(s.get("one_on_one", False)),
                         "defs_in_cone": d, "gk_in_cone": g,
                         "sb_xg": s.get("statsbomb_xg"), "goal": int(s["outcome"]["name"] == "Goal")})
        return rows

    with ThreadPoolExecutor(8) as ex:
        return pd.DataFrame([r for rows in ex.map(one, ids) for r in rows])


def build_pipeline():
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), core.NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), core.CAT_FEATURES)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000))])


if __name__ == "__main__":
    df = core.add_geometry(load_shots())
    X, y, g = df[core.NUM_FEATURES + core.CAT_FEATURES], df["goal"], df["match_id"]
    print(f"{len(df)} tirs, {y.mean():.1%} de buts")

    # 1) ÉVALUATION HONNÊTE : split par match, test utilisé une seule fois
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, g))
    pipe = build_pipeline().fit(X.iloc[tr], y.iloc[tr])
    p = pipe.predict_proba(X.iloc[te])[:, 1]
    metrics = {"auc_test": round(roc_auc_score(y.iloc[te], p), 4),
               "brier_test": round(brier_score_loss(y.iloc[te], p), 4),
               "auc_statsbomb_ref": round(roc_auc_score(y.iloc[te], df["sb_xg"].iloc[te]), 4),
               "n_shots": int(len(df)), "goal_rate": round(float(y.mean()), 4)}
    print("Métriques test :", metrics)

    # 2) SEUIL "grosse occasion" selon les coûts (FN=5, FP=1), choisi par CV groupée sur le train
    Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], g.iloc[tr]
    p_cv = np.zeros(len(Xtr))
    for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
        p_cv[b] = clone(pipe).fit(Xtr.iloc[a], ytr.iloc[a]).predict_proba(Xtr.iloc[b])[:, 1]
    ths = np.linspace(0.02, 0.6, 59)
    costs = [5 * confusion_matrix(ytr, p_cv >= t).ravel()[2] + confusion_matrix(ytr, p_cv >= t).ravel()[1] for t in ths]
    threshold = float(round(ths[int(np.argmin(costs))], 2))

    # 3) MODÈLE FINAL : réentraîné sur TOUTES les données (plus de buts = estimation plus stable)
    final = build_pipeline().fit(X, y)
    joblib.dump(final, core.MODEL_PATH)

    meta = {"metrics": metrics, "threshold_big_chance": threshold,
            "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in core.CAT_FEATURES},
            "model": "Régression logistique (StatsBomb Open Data, Coupe du monde 2018+2022)"}
    json.dump(meta, open(core.META_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Modèle sauvegardé :", core.MODEL_PATH, "| seuil grosse occasion :", threshold)
