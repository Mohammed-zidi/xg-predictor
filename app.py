# -*- coding: utf-8 -*-
"""
app.py : application web (Streamlit) qui CONSOMME le modèle xG.
Lancer :  streamlit run app.py
- Si la variable d'environnement / secret API_URL existe -> l'app appelle l'API REST.
- Sinon -> elle charge directement model.joblib (mode autonome, idéal pour Streamlit Cloud).
"""
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle

import xg_core as core

st.set_page_config(page_title="xG Predictor", page_icon="⚽", layout="wide")


# ------------------------------------------------------------------ accès au modèle
def get_api_url():
    try:
        return st.secrets.get("API_URL") or os.getenv("API_URL")
    except Exception:                       # pas de fichier secrets.toml
        return os.getenv("API_URL")


@st.cache_resource
def local_model():
    return core.load_model()                # (pipeline, metadata)


def score(raw: pd.DataFrame) -> np.ndarray:
    """Retourne les xG : via l'API si configurée, sinon via le modèle local."""
    api = get_api_url()
    if api:
        r = requests.post(api.rstrip("/") + "/predict_batch", json=raw.to_dict("records"), timeout=30)
        r.raise_for_status()
        return np.array([d["xg"] for d in r.json()])
    model, _ = local_model()
    return core.predict_xg(model, raw)


model, meta = local_model()
cats = meta["categories"]
THRESH = meta["threshold_big_chance"]

# ------------------------------------------------------------------ interface
st.title("⚽ xG Predictor : probabilité qu'un tir soit un but")
st.caption(f"Source des données : StatsBomb Open Data · Mode : "
           f"{'API REST (' + get_api_url() + ')' if get_api_url() else 'modèle local'}")

tab1, tab2, tab3 = st.tabs(["🎯 Simuler un tir", "📂 Scorer un fichier CSV", "ℹ️ À propos du modèle"])

# ============================ TAB 1 : simulateur ============================
with tab1:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Paramètres du tir")
        x = st.slider("Distance du but (profondeur, x)", 60, 119, 108,
                      help="120 = ligne de but. Le point de penalty est à x=108.")
        y = st.slider("Position latérale (y)", 0, 80, 40, help="40 = axe du but.")
        body = st.selectbox("Partie du corps", cats["body_part"], index=cats["body_part"].index("Right Foot"))
        stype = st.selectbox("Type de tir", cats["shot_type"], index=cats["shot_type"].index("Open Play"))
        tech = st.selectbox("Technique", cats["technique"], index=cats["technique"].index("Normal"))
        pattern = st.selectbox("Phase de jeu", cats["play_pattern"], index=cats["play_pattern"].index("Regular Play"))
        c1, c2, c3 = st.columns(3)
        pressure = c1.checkbox("Sous pression")
        first = c2.checkbox("Du 1er temps")
        one = c3.checkbox("1 contre 1")
        defs = st.slider("Défenseurs dans le cône de tir", 0, 6, 1)
        gk = st.checkbox("Gardien dans le cône de tir", value=True)

    shot = pd.DataFrame([{"x": x, "y": y, "body_part": body, "shot_type": stype, "technique": tech,
                          "play_pattern": pattern, "under_pressure": int(pressure), "first_time": int(first),
                          "one_on_one": int(one), "defs_in_cone": defs, "gk_in_cone": int(gk)}])
    xg = float(score(shot)[0])

    with right:
        m1, m2 = st.columns(2)
        m1.metric("xG (probabilité de but)", f"{xg:.1%}")
        m2.metric("Verdict", "🔥 Grosse occasion" if xg >= THRESH else "Occasion modeste",
                  help=f"Seuil = {THRESH} (choisi pour minimiser le coût d'erreurs, voir Projet)")

        # --- carte : demi-terrain + cône de tir + heatmap du xG pour les mêmes réglages
        gx, gy = np.meshgrid(np.arange(60, 120, 2), np.arange(0, 81, 2))
        grid = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel()})
        for k, v in shot.drop(columns=["x", "y"]).iloc[0].items():
            grid[k] = v
        grid["xg"] = score(grid[core.RAW_FIELDS])

        fig, ax = plt.subplots(figsize=(6.5, 5))
        hm = ax.pcolormesh(gy, gx, grid["xg"].values.reshape(gx.shape), cmap="YlOrRd", alpha=0.75, shading="auto")
        plt.colorbar(hm, ax=ax, label="xG si tir depuis ce point")
        ax.add_patch(Rectangle((18, 102), 44, 18, fill=False, ec="k"))      # surface de réparation
        ax.add_patch(Rectangle((30, 114), 20, 6, fill=False, ec="k"))       # petite surface
        ax.add_patch(Rectangle((36, 120), 8, 1.5, fc="k"))                  # but
        ax.add_patch(Polygon([(y, x), (36, 120), (44, 120)], fill=False, ec="b", ls="--"))   # cône
        ax.scatter([y], [x], s=120, c="blue", edgecolors="white", zorder=5, label="Ton tir")
        ax.set_xlim(0, 80); ax.set_ylim(60, 122); ax.invert_xaxis()
        ax.set_xlabel("y (largeur)"); ax.set_ylabel("x (vers le but)"); ax.legend(loc="lower left")
        ax.set_title("Où le tir vaut-il le plus ? (mêmes réglages)")
        st.pyplot(fig)

# ============================ TAB 2 : batch CSV ============================
with tab2:
    st.write("Charge un CSV de tirs. Colonnes requises : `" + "`, `".join(core.RAW_FIELDS) + "`")
    template = pd.DataFrame([{"x": 108, "y": 40, "body_part": "Right Foot", "shot_type": "Open Play",
                              "technique": "Normal", "play_pattern": "Regular Play", "under_pressure": 0,
                              "first_time": 0, "one_on_one": 0, "defs_in_cone": 0, "gk_in_cone": 1}])
    st.download_button("⬇️ Télécharger un modèle de CSV", template.to_csv(index=False), "modele_tirs.csv")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up:
        data = pd.read_csv(up)
        missing = [c for c in core.RAW_FIELDS if c not in data.columns]
        if missing:
            st.error(f"Colonnes manquantes : {missing}")
        else:
            data["xG"] = score(data[core.RAW_FIELDS]).round(4)
            st.dataframe(data)
            st.metric("xG total (nombre de buts attendus)", f"{data['xG'].sum():.2f}")
            st.download_button("⬇️ Télécharger les résultats", data.to_csv(index=False), "tirs_xg.csv")

# ============================ TAB 3 : à propos ============================
with tab3:
    mt = meta["metrics"]
    st.write(f"**Modèle :** {meta['model']}")
    a, b, c = st.columns(3)
    a.metric("AUC test", mt["auc_test"], help="Évalué sur des matchs jamais vus (split par match)")
    b.metric("Brier test", mt["brier_test"])
    c.metric("AUC xG StatsBomb (réf.)", mt["auc_statsbomb_ref"])
    st.markdown("""
**Limites** : peu de buts (~12 %), uniquement des Coupes du monde, pas d'info sur le joueur ni le gardien.
Le xG est une **probabilité**, pas une certitude : un tir à 10 % marque 1 fois sur 10 en moyenne.
""")
