"""Application Streamlit – Qui possède un compte bancaire ?
Projet de fin de module Apprentissage automatique – Maguette Leye.

Charge le Pipeline final (préparation + forêt aléatoire) et son seuil,
puis prédit la probabilité qu'une personne possède un compte bancaire.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Qui possède un compte bancaire ?", page_icon="🏦", layout="wide")

# ---------- Style (rose poudré) ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, input, div[data-baseweb] {font-family: 'DM Sans', sans-serif;}
h1, h2, h3 {font-family: 'Cormorant Garamond', Georgia, serif !important; color: #4A3636 !important; font-weight: 700 !important;}
.block-container {padding-top: 2.2rem; max-width: 1150px;}
.kicker {letter-spacing: 3px; font-size: 0.8rem; color: #9A6A62; font-weight: 500;}
.hero {background: #F6EEEA; border-radius: 22px; padding: 2rem 2.4rem; margin-bottom: 1.6rem; position: relative; overflow: hidden;}
.hero h1 {font-size: 3rem; margin: 0.2rem 0 0.4rem 0; line-height: 1.05;}
.hero p {color: #7A5E58; font-size: 1.05rem; max-width: 640px; margin: 0;}
.hero .dot1 {position:absolute; right:-40px; top:-60px; width:230px; height:230px; border-radius:50%; background:#E8D2CB;}
.hero .dot2 {position:absolute; right:70px; bottom:-40px; width:110px; height:110px; border-radius:50%; background:#C49A90;}
.card {background: #FFFDFC; border: 1.5px solid #E8D2CB; border-radius: 18px; padding: 1.4rem 1.6rem;}
.big {font-family: 'Cormorant Garamond', Georgia, serif; font-size: 3.6rem; font-weight: 700; color: #9A6A62; line-height: 1;}
.label {color: #7A5E58; font-size: 0.9rem;}
.verdict-yes {background:#9A6A62; color:#FFFDFC; border-radius:14px; padding:0.9rem 1.2rem; font-weight:500;}
.verdict-no {background:#E8D2CB; color:#4A3636; border-radius:14px; padding:0.9rem 1.2rem; font-weight:500;}
.bar {height: 14px; border-radius: 8px; background: #F6EEEA; position: relative; margin: 0.8rem 0 0.3rem 0;}
.bar .fill {height: 14px; border-radius: 8px; background: #C49A90;}
.bar .tick {position:absolute; top:-5px; width:2px; height:24px; background:#4A3636;}
.small {color:#7A5E58; font-size:0.85rem;}
div.stButton > button {background:#9A6A62; color:#FFFDFC; border:none; border-radius:12px; padding:0.6rem 1.4rem; font-weight:500;}
div.stButton > button:hover {background:#4A3636; color:#FFFDFC;}
.stApp {background:#FCF8F6;}
button[data-baseweb="tab"][aria-selected="true"] p {color:#9A6A62 !important;}
div[data-baseweb="tab-highlight"] {background-color:#9A6A62 !important;}
</style>
""", unsafe_allow_html=True)

# ---------- Modèle ----------
MODELE = Path(__file__).parent / "modele_inclusion_financiere.joblib"


@st.cache_resource
def charger_modele():
    obj = joblib.load(MODELE)
    return obj["pipeline"], float(obj["seuil"])


# Libellés français -> valeurs d'origine du jeu de données
PAYS = {"Kenya": "Kenya", "Rwanda": "Rwanda", "Tanzanie": "Tanzania", "Ouganda": "Uganda"}
MILIEU = {"Rural": "Rural", "Urbain": "Urban"}
OUI_NON = {"Oui": "Yes", "Non": "No"}
GENRE = {"Femme": "Female", "Homme": "Male"}
LIEN = {"Chef de ménage": "Head of Household", "Conjoint(e)": "Spouse", "Enfant": "Child",
        "Parent": "Parent", "Autre membre de la famille": "Other relative", "Autre, hors famille": "Other non-relatives"}
STATUT = {"Marié(e) / en couple": "Married/Living together", "Célibataire": "Single/Never Married",
          "Veuf / veuve": "Widowed", "Divorcé(e) / séparé(e)": "Divorced/Seperated", "Ne sait pas": "Dont know"}
INSTRUCTION = {"Aucune instruction": "No formal education", "Primaire": "Primary education",
               "Secondaire": "Secondary education", "Formation professionnelle": "Vocational/Specialised training",
               "Supérieur": "Tertiary education", "Autre / ne sait pas": "Other/Dont know/RTA"}
EMPLOI = {"Indépendant": "Self employed", "Agriculture et pêche": "Farming and Fishing",
          "Salarié du privé": "Formally employed Private", "Salarié du public": "Formally employed Government",
          "Emploi informel": "Informally employed", "Dépend de transferts d'argent": "Remittance Dependent",
          "Dépend d'aides publiques": "Government Dependent", "Autre revenu": "Other Income",
          "Sans revenu": "No Income", "Ne sait pas / refus": "Dont Know/Refuse to answer"}

EXEMPLES = {
    "Salariée urbaine diplômée": dict(pays="Kenya", milieu="Urbain", tel="Oui", genre="Femme", age=34, menage=3,
                                      lien="Chef de ménage", statut="Marié(e) / en couple", instr="Supérieur", emploi="Salarié du privé"),
    "Agriculteur rural": dict(pays="Rwanda", milieu="Rural", tel="Oui", genre="Homme", age=41, menage=6,
                              lien="Chef de ménage", statut="Marié(e) / en couple", instr="Primaire", emploi="Agriculture et pêche"),
    "Veuve âgée sans téléphone": dict(pays="Tanzanie", milieu="Rural", tel="Non", genre="Femme", age=67, menage=2,
                                      lien="Chef de ménage", statut="Veuf / veuve", instr="Aucune instruction", emploi="Dépend d'aides publiques"),
}
DEFAUT = EXEMPLES["Agriculteur rural"]
for k, v in DEFAUT.items():
    st.session_state.setdefault(k, v)


def appliquer(nom):
    for k, v in EXEMPLES[nom].items():
        st.session_state[k] = v


# ---------- En-tête ----------
st.markdown("""
<div class="hero"><div class="dot1"></div><div class="dot2"></div>
<div class="kicker">PROJET DE FIN DE MODULE · APPRENTISSAGE AUTOMATIQUE</div>
<h1>Qui possède un compte bancaire&nbsp;?</h1>
<p>Renseignez le profil d'une personne : le modèle estime sa probabilité d'avoir un compte bancaire,
à partir de 23 524 personnes interrogées au Kenya, au Rwanda, en Tanzanie et en Ouganda.</p>
</div>
""", unsafe_allow_html=True)

if not MODELE.exists():
    st.error("Le fichier modele_inclusion_financiere.joblib est introuvable : placez-le à côté de app.py.")
    st.stop()

pipeline, seuil = charger_modele()

onglet_test, onglet_modele = st.tabs(["Tester un profil", "À propos du modèle"])

with onglet_test:
    st.markdown('<p class="label">Profils d\'exemple</p>', unsafe_allow_html=True)
    cols = st.columns(len(EXEMPLES))
    for c, nom in zip(cols, EXEMPLES):
        c.button(nom, on_click=appliquer, args=(nom,), use_container_width=True)

    gauche, droite = st.columns([1.35, 1], gap="large")
    with gauche:
        st.subheader("Profil de la personne")
        a, b = st.columns(2)
        a.selectbox("Pays", list(PAYS), key="pays")
        b.selectbox("Milieu", list(MILIEU), key="milieu")
        a.selectbox("Accès à un téléphone", list(OUI_NON), key="tel")
        b.selectbox("Genre", list(GENRE), key="genre")
        a.number_input("Âge", min_value=16, max_value=100, step=1, key="age")
        b.number_input("Taille du ménage", min_value=1, max_value=21, step=1, key="menage")
        a.selectbox("Lien avec le chef de ménage", list(LIEN), key="lien")
        b.selectbox("Statut matrimonial", list(STATUT), key="statut")
        a.selectbox("Niveau d'instruction", list(INSTRUCTION), key="instr")
        b.selectbox("Type d'emploi", list(EMPLOI), key="emploi")

    s = st.session_state
    personne = pd.DataFrame([{
        "country": PAYS[s.pays], "location_type": MILIEU[s.milieu], "cellphone_access": OUI_NON[s.tel],
        "household_size": int(s.menage), "age_of_respondent": int(s.age), "gender_of_respondent": GENRE[s.genre],
        "relationship_with_head": LIEN[s.lien], "marital_status": STATUT[s.statut],
        "education_level": INSTRUCTION[s.instr], "job_type": EMPLOI[s.emploi],
    }])
    proba = float(pipeline.predict_proba(personne)[0, 1])
    oui = proba >= seuil
    seuil_txt = f"{seuil:.2f}".replace(".", ",")

    with droite:
        st.subheader("Résultat")
        verdict = ('<div class="verdict-yes">Probablement titulaire d’un compte</div>' if oui
                   else '<div class="verdict-no">Probablement sans compte bancaire</div>')
        st.markdown(f"""
        <div class="card">
          <p class="label">Probabilité d'avoir un compte</p>
          <div class="big">{proba*100:.0f}&nbsp;%</div>
          <div class="bar"><div class="fill" style="width:{proba*100:.1f}%"></div>
            <div class="tick" style="left:{seuil*100:.0f}%"></div></div>
          <p class="small">Le trait marque le seuil de décision ({seuil_txt}).</p>
          {verdict}
        </div>
        """, unsafe_allow_html=True)
        st.markdown(" ")
        st.caption("Le résultat se met à jour à chaque modification du profil. "
                   "Il s'agit d'une estimation statistique, pas d'une décision sur une personne.")

with onglet_modele:
    st.subheader("Le modèle en bref")
    k1, k2, k3, k4 = st.columns(4)
    for col, val, lab in [(k1, "0,566", "F1 (Oui) sur le test"), (k2, "0,873", "AUC ROC sur le test"),
                          (k3, "64 %", "des bancarisés retrouvés"), (k4, "0,60", "seuil de décision")]:
        col.markdown(f'<div class="card"><div class="big" style="font-size:2.6rem">{val}</div>'
                     f'<p class="label">{lab}</p></div>', unsafe_allow_html=True)
    st.markdown(" ")
    st.markdown("""
**Méthode.** Forêt aléatoire de 200 arbres (class_weight équilibré, feuilles d'au moins 5 personnes), dans un Pipeline
avec imputation, standardisation et encodage one-hot. Réglages choisis par validation croisée à 5 plis,
seuil choisi sur le jeu d'apprentissage, évaluation finale sur un jeu de test utilisé une seule fois.

**Facteurs les plus importants.** Niveau d'instruction, accès au téléphone, pays, type d'emploi et milieu.

**Limites.** Données d'enquête 2016–2018 de quatre pays d'Afrique de l'Est. Le modèle repère moins bien les
bancarisés en milieu rural, au Rwanda et chez les femmes, et ne s'applique pas tel quel à un autre pays.

**Usage responsable.** Cet outil sert à orienter des actions d'inclusion financière, jamais à refuser un service à une personne.
""")
    st.caption("Données : Zindi, « Financial Inclusion in Africa ». Projet réalisé par Maguette Leye, "
               "École Polytechnique, Université Amadou Mahtar Mbow, 2025–2026.")
