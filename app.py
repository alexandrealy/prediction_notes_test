import joblib
import pandas as pd
import streamlit as st

@st.cache_resource                 # charge le modèle une seule fois
def charger_modele():
    return joblib.load("modele_notes.joblib")

modele = charger_modele()

st.title("Prédire une note")
st.subheader("Cette appli si elle marche est une fierté pour moi")
heures = st.number_input("Heures de révision", 0.0, 10.0, 3.0)

if st.button("Prédire"):
    donnees = pd.DataFrame({"heures": [heures]})   # mêmes colonnes qu'à l'entraînement
    note = modele.predict(donnees)[0]
    st.success(f"Note estimée : {note:.1f}")