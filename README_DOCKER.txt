# Application de Prédiction de Prêt

## 1. Prérequis
- Installer Docker Desktop
- Vérifier : docker --version

## 2. Installation & Lancement

Dans un terminal, dans ce dossier :

    docker compose up --build

## 3. Accès aux interfaces

API FastAPI :
    http://localhost:8001/docs

Interface utilisateur (Streamlit) :
    http://localhost:8501

## 4. Arrêter les services

Dans le terminal :
    CTRL + C

Ou :
    docker compose down

## 5. Structure du projet
- /models : modèle .keras + preprocessor.pkl
- app.py : API FastAPI
- docker-compose.yml : orchestration automatique
- Dockerfile : construction des conteneurs
