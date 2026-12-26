# Qui possède un compte bancaire ? – application

Application Streamlit du projet de fin de module Apprentissage automatique (Sujet 1, inclusion financière).
Elle charge le Pipeline final (préparation + forêt aléatoire, seuil 0,60) et estime la probabilité
qu'une personne possède un compte bancaire à partir de son profil.

## Fichiers
- `app.py` : l'application
- `modele_inclusion_financiere.joblib` : le modèle sauvegardé par le carnet (étape 11)
- `requirements.txt` : bibliothèques ; la version de scikit-learn doit être celle du carnet

## Lancer en local
```
pip install -r requirements.txt
streamlit run app.py
```

Données : Zindi, « Financial Inclusion in Africa ». Réalisé par Maguette Leye, 2025–2026.
