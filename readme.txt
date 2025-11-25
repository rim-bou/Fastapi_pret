# Projet : API de Prédiction de Prêt (FastAPI + Streamlit)

Ce projet propose :

- Une API FastAPI capable de prédire un montant de prêt (`/predict`), vérifier l’état du serveur (`/health`) et réentraîner le modèle avec de nouvelles données (`/retrain`).
- Une interface Streamlit permettant d’interagir facilement avec l’API.
- Un modèle de Machine Learning réentraînable.
- Une journalisation (logging) avancée grâce à loguru.

------------------------------------------------------------
STRUCTURE DU PROJET
------------------------------------------------------------

fastapi_pret/
│
├── app.py                         # API FastAPI
├── app_streamlit.py               # Interface utilisateur Streamlit
│
├── models/
│   ├── model_2024_08.pkl          # Modèle ML sauvegardé
│   ├── preprocessor.pkl           # Préprocesseur sauvegardé
│   └── models.py                  # Architecture du réseau
│
├── modules/
│   ├── preprocess.py              # Prétraitement des données
│   ├── evaluate.py                # Fonctions de métriques
│   └── print_draw.py              # Affichage console (optionnel)
│
├── data/
│   ├── df_old.csv                 # Anciennes données
│   └── df_new.csv                 # Nouvelles données
│
├── logs/
│   └── app.log                    # Logs générés par loguru
│
├── requirements.txt
└── README.txt

------------------------------------------------------------
INSTALLATION
------------------------------------------------------------

1. Cloner le projet :
   git clone <ton_repo>
   cd fastapi_pret

2. Créer un environnement virtuel :
   python -m venv .venv

3. Activer l’environnement virtuel :
   Windows PowerShell :
   .\.venv\Scripts\Activate.ps1

4. Installer les dépendances :
   pip install -r requirements.txt

------------------------------------------------------------
LANCER L’API FASTAPI
------------------------------------------------------------

uvicorn app:app --reload --port 8001

API disponible sur :
http://127.0.0.1:8001/docs

------------------------------------------------------------
TESTER LES ROUTES
------------------------------------------------------------

/health  → Vérifie que le modèle est chargé  
/predict → Fait une prédiction  
/retrain → Réentraîne un modèle

------------------------------------------------------------
LANCER STREAMLIT
------------------------------------------------------------

Dans un deuxième terminal :

streamlit run app_streamlit.py

Interface disponible :
http://localhost:8501

------------------------------------------------------------
JOURNALISATION AVEC LOGURU
------------------------------------------------------------

Les logs sont enregistrés ici :
fastapi_pret/logs/app.log

Contient :
- démarrage de l’API
- erreurs
- appels à /predict
- appels à /retrain
- sauvegarde du modèle

------------------------------------------------------------
REENTRAINEMENT DU MODÈLE
------------------------------------------------------------

Le réentraînement crée un NOUVEAU modèle vierge, l’entraîne avec votre CSV
puis le sauvegarde dans models/model_2024_08.pkl.

Cela permet de mettre à jour le modèle sans redéployer l’API.

------------------------------------------------------------
REQUIREMENTS
------------------------------------------------------------

fastapi
uvicorn
pydantic
pandas
numpy
joblib
tensorflow
scikit-learn
loguru
streamlit

------------------------------------------------------------
FIN DU README
------------------------------------------------------------
