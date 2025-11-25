from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pandas as pd


def split(X, y, test_size=0.2, random_state=42):
    """
    Simple split train / test.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def preprocessing(df: pd.DataFrame):
    """
    Preprocessing des donnees pour le modele.
    On utilise uniquement:
    - age (numerique)
    - revenu_estime_mois (numerique)
    - region (categorielle)
    La cible est:
    - montant_pret
    """

    FEATURE_COLS = ["age", "revenu_estime_mois", "region"]
    TARGET_COL = "montant_pret"

    # Verification que les colonnes existent
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le dataframe: {missing}")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    numeric_cols = ["age", "revenu_estime_mois"]
    cat_cols = ["region"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )

    X_transformed = preprocessor.fit_transform(X)
    return X_transformed, y, preprocessor
