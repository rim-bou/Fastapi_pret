# app_streamlit.py

import streamlit as st
import pandas as pd
import requests

import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")



st.set_page_config(page_title="Prediction de Pret", layout="centered")

st.title("Application de Prediction de Pret")
st.write("Interface Streamlit connectee a l API FastAPI")

tab1, tab2 = st.tabs(["Prediction", "Reentrainement"])

# ------------------------------------------------
# Onglet 1 : Prediction
# ------------------------------------------------
with tab1:
    st.header("Faire une prediction")

    age = st.number_input("Age", min_value=18, max_value=99, value=30)
    revenu = st.number_input("Revenu estime par mois (EUR)", min_value=0, max_value=20000, value=2500)
    region = st.selectbox("Region", ["Nord", "Sud", "Est", "Ouest"])

    if st.button("Predire"):
        payload = {
            "data": [
                {
                    "age": age,
                    "revenu_estime_mois": revenu,
                    "region": region,
                }
            ]
        }

        try:
            response = requests.post(f"{API_URL}/predict", json=payload)
            if response.status_code == 200:
                pred = response.json()["predictions"][0]
                st.success(f"Montant de pret estime : {pred:.2f} EUR")
            else:
                st.error(f"Erreur API: {response.text}")
        except Exception as e:
            st.error(f"Erreur de connexion a l API: {e}")

    st.subheader("Etat du serveur")
    if st.button("Verifier /health"):
        try:
            resp = requests.get(f"{API_URL}/health")
            if resp.status_code == 200:
                st.json(resp.json())
            else:
                st.error("Impossible de contacter /health.")
        except Exception as e:
            st.error(f"Erreur de connexion: {e}")


# ------------------------------------------------
# Onglet 2 : Reentrainement
# ------------------------------------------------
with tab2:
    st.header("Reentrainement du modele")

    st.write("Charger un fichier CSV contenant des donnees avec la colonne 'montant_pret'.")

    uploaded_file = st.file_uploader("Importer un fichier CSV", type=["csv"])

    epochs = st.number_input("Nombre d epochs pour le reentrainement", min_value=5, max_value=200, value=40)

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Apercu du fichier :")
        st.dataframe(df.head())

        if st.button("Lancer le reentrainement"):
            data_json = {
                "epochs": int(epochs),
                "data": df.to_dict(orient="records"),
            }

            with st.spinner("Reentrainement en cours..."):
                try:
                    response = requests.post(f"{API_URL}/retrain", json=data_json)
                except Exception as e:
                    st.error(f"Erreur de connexion a l API: {e}")
                else:
                    if response.status_code == 200:
                        st.success("Nouveau modele entraine et sauvegarde.")
                        st.json(response.json())
                    else:
                        st.error("Erreur lors du reentrainement.")
                        st.write(response.text)
