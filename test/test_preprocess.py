import os
import sys

# Ajoute le dossier racine du projet (fastapi_pret) au chemin Python
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))





import pandas as pd
import pytest

from modules.preprocess import preprocessing

def test_preprocessing_ok():
    # DataFrame minimal avec les bonnes colonnes
    df = pd.DataFrame([
        {"age": 30, "revenu_estime_mois": 2500, "region": "Nord", "montant_pret": 15000},
        {"age": 45, "revenu_estime_mois": 3200, "region": "Sud", "montant_pret": 20000},
    ])

    X, y, preprocessor = preprocessing(df)

    # y doit avoir 2 valeurs
    assert len(y) == 2
    # X doit avoir 2 lignes aussi
    assert X.shape[0] == 2
    # le preprocessor ne doit pas être None
    assert preprocessor is not None


def test_preprocessing_missing_column():
    # il manque la colonne 'region'
    df = pd.DataFrame([
        {"age": 30, "revenu_estime_mois": 2500, "montant_pret": 15000}
    ])

    with pytest.raises(ValueError):
        preprocessing(df)
