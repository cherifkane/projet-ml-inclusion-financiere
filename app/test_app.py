"""Vérifie que l'application donne les mêmes résultats que le carnet."""
from pathlib import Path

import joblib
import numpy as np
from streamlit.testing.v1 import AppTest

ici = Path(__file__).parent
obj = joblib.load(ici / "modele.joblib")

p = obj["modele"].predict_proba(obj["exemples"])[:, 1]
assert np.allclose(p, obj["proba_exemples"]), "Le modèle rechargé diffère du carnet"
print("1. Modèle rechargé : mêmes probabilités que le carnet")

app = AppTest.from_file(str(ici / "app.py"), default_timeout=60).run()
assert not app.exception, app.exception

for i, attendu in enumerate(obj["proba_exemples"]):
    app.selectbox(key="exemple").set_value(i).run()
    assert not app.exception, app.exception
    texte = f"{100 * attendu:.1f}".replace(".", ",") + " %"
    decision = "Yes" if attendu >= obj["seuil"] else "No"
    message = app.success if decision == "Yes" else app.warning
    assert app.metric[0].value == texte, (app.metric[0].value, texte)
    assert f"({decision})" in message[0].value
    print(f"2. Cas n° {i + 1} : {decision}, {texte} (identique au carnet)")

print("TOUS LES TESTS PASSENT")
