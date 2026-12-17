from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Inclusion financière", page_icon="🏦")


@st.cache_resource
def charger():
    return joblib.load(Path(__file__).parent / "modele.joblib")


obj = charger()
modele, seuil, colonnes = obj["modele"], obj["seuil"], obj["colonnes"]

NOMS = {
    "country": "Pays",
    "location_type": "Milieu",
    "cellphone_access": "Accès au téléphone",
    "household_size": "Taille du ménage",
    "age_of_respondent": "Âge",
    "gender_of_respondent": "Genre",
    "relationship_with_head": "Lien avec le chef de ménage",
    "marital_status": "Statut matrimonial",
    "education_level": "Niveau d’instruction",
    "job_type": "Type d’emploi",
}
TRADUCTIONS = {
    "Rwanda": "Rwanda", "Tanzania": "Tanzanie", "Uganda": "Ouganda",
    "Rural": "Rural", "Urban": "Urbain", "Yes": "Oui", "No": "Non",
    "Female": "Femme", "Male": "Homme",
    "Head of Household": "Chef de ménage", "Spouse": "Conjoint(e)", "Child": "Enfant",
    "Parent": "Parent", "Other relative": "Autre membre de la famille",
    "Other non-relatives": "Autre, sans lien de parenté",
    "Married/Living together": "Marié(e) ou en couple",
    "Divorced/Seperated": "Divorcé(e) ou séparé(e)", "Widowed": "Veuf ou veuve",
    "Single/Never Married": "Célibataire", "Dont know": "Ne sait pas",
    "No formal education": "Aucune instruction", "Primary education": "Primaire",
    "Secondary education": "Secondaire", "Tertiary education": "Supérieur",
    "Vocational/Specialised training": "Formation professionnelle",
    "Other/Dont know/RTA": "Autre, ne sait pas ou refus",
    "Farming and Fishing": "Agriculture et pêche", "Self employed": "Indépendant",
    "Formally employed Government": "Salarié de l’État",
    "Formally employed Private": "Salarié du privé",
    "Informally employed": "Emploi informel",
    "Remittance Dependent": "Dépend de transferts d’argent",
    "Government Dependent": "Dépend d’aides de l’État",
    "Other Income": "Autre revenu", "No Income": "Sans revenu",
    "Dont Know/Refuse to answer": "Ne sait pas ou refus",
}


def fr(valeur):
    return TRADUCTIONS.get(valeur, str(valeur))


def nombre(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def scores(lignes):
    return modele.predict_proba(lignes[colonnes])[:, 1]


def natif(v):
    return v.item() if hasattr(v, "item") else v


for col in colonnes:
    st.session_state.setdefault(col, obj["reference"][col])


def remplir_exemple():
    i = st.session_state["exemple"]
    if i is not None:
        for col in colonnes:
            st.session_state[col] = natif(obj["exemples"].iloc[i][col])


st.title("Qui possède un compte bancaire ?")
st.write(
    "Saisissez le profil d’une personne. Le modèle estime si elle possède un compte "
    "bancaire, pour aider une institution de microfinance à orienter son accompagnement."
)

st.selectbox(
    "Pré-remplir avec un cas du carnet (facultatif)",
    range(len(obj["exemples"])), index=None, key="exemple",
    format_func=lambda i: f"Cas de test n° {i + 1}",
    placeholder="Choisir un cas", on_change=remplir_exemple,
)

with st.form("profil"):
    gauche, droite = st.columns(2)
    for i, col in enumerate(colonnes):
        with gauche if i % 2 == 0 else droite:
            if col in obj["bornes"]:
                mini, maxi = obj["bornes"][col]
                st.number_input(NOMS[col], min_value=mini, max_value=maxi, step=1, key=col)
            else:
                st.selectbox(NOMS[col], obj["modalites"][col], format_func=fr, key=col)
    st.form_submit_button("Prédire", type="primary")

saisie = pd.DataFrame([{col: st.session_state[col] for col in colonnes}])
p = float(scores(saisie)[0])

st.subheader("Résultat")
if p >= seuil:
    st.success("**Prédiction : possède un compte bancaire (Yes)**")
else:
    st.warning("**Prédiction : n’a pas de compte bancaire (No)**. "
               "Profil à considérer pour un accompagnement.")

st.metric("Probabilité estimée d’avoir un compte", f"{nombre(100 * p, 1)} %")
st.markdown(
    f"""<div role="img" aria-label="Score {nombre(p)}, seuil {nombre(seuil)}"
 style="position:relative;height:16px;border-radius:8px;background:rgba(128,128,128,.25)">
<div style="width:{100 * p:.1f}%;height:100%;border-radius:8px;background:#2f6fb0"></div>
<div style="position:absolute;left:{100 * seuil:.1f}%;top:-5px;width:3px;height:26px;background:#d9480f"></div>
</div>""",
    unsafe_allow_html=True,
)
st.caption(
    f"Le trait orange est le seuil de décision ({nombre(seuil)}). La classe rare a reçu plus "
    "de poids à l’entraînement : cette probabilité est un score du modèle, pas une "
    "fréquence réelle observée."
)

# Explication : on remplace une variable à la fois par la valeur la plus courante
variantes = []
for col in colonnes:
    autre = saisie.copy()
    autre[col] = obj["reference"][col]
    variantes.append(autre)
ecarts = p - scores(pd.concat(variantes, ignore_index=True))
importants = sorted(zip(colonnes, ecarts), key=lambda x: abs(x[1]), reverse=True)
importants = [(c, e) for c, e in importants if abs(e) >= 0.01][:3]

st.subheader("Ce qui pèse dans ce résultat")
if not importants:
    st.write("Ce profil est proche du profil le plus courant.")
for col, e in importants:
    sens = "monte" if e > 0 else "baisse"
    st.markdown(
        f"- **{NOMS[col]} : {fr(saisie[col].iloc[0])}**. Le score {sens} de "
        f"{nombre(100 * abs(e), 1)} points par rapport à la valeur courante "
        f"« {fr(obj['reference'][col])} »."
    )
st.caption("Ces écarts décrivent le comportement du modèle. Ils ne prouvent pas une cause.")

with st.expander("Ce que fait le modèle, sa performance et ses limites"):
    s = obj["scores"]
    st.markdown(
        f"""
Une **forêt aléatoire** apprise sur des enquêtes menées au Kenya, au Rwanda, en Tanzanie
et en Ouganda (2016-2018).

Sur le jeu de test : **F1 = {nombre(s['F1'])}**, précision = {nombre(s['Précision'])},
rappel = {nombre(s['Rappel'])}, AUC ROC = {nombre(s['AUC ROC'])}.

**Limites**
- Environ une prédiction « Yes » sur deux est fausse.
- Le modèle est moins bon en milieu rural.
- Il se transpose mal à un pays absent de l’apprentissage : il n’est pas validé pour le Sénégal.
- Les données ne contiennent ni le revenu ni l’usage du mobile money.
"""
    )
st.info("Cet outil sert à orienter un accompagnement. Il ne doit jamais servir à refuser "
        "un crédit ou un service.")
