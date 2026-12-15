# -*- coding: utf-8 -*-
"""Exemple : consommer l'API xG depuis n'importe quel programme Python."""
import requests

API = "http://127.0.0.1:8000"          # remplace par l'URL publique après déploiement

shot = {"x": 108, "y": 40, "body_part": "Right Foot", "shot_type": "Open Play",
        "technique": "Normal", "play_pattern": "Regular Play", "under_pressure": 0,
        "first_time": 0, "one_on_one": 0, "defs_in_cone": 0, "gk_in_cone": 1}

r = requests.post(f"{API}/predict", json=shot, timeout=30)
r.raise_for_status()
print(r.json())          # {'xg': 0.2555, 'big_chance': True, 'threshold': 0.17}
