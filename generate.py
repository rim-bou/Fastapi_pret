# generate_artifacts.py

from os.path import join
import pandas as pd
import joblib

from modules.preprocess import preprocessing, split
from models.models import create_nn_model, train_model, model_predict
from modules.evaluate import evaluate_performance

DATA_DIR = "data"
MODELS_DIR = "models"

def main():
    # 1) Charger les donnees
    df = pd.read_csv(join(DATA_DIR, "df_new.csv"))

    # 2) Preprocessing: X, y, preprocessor
    X, y, preprocessor = preprocessing(df)

    # 3) Sauvegarder le preprocessor dans models/preprocessor.pkl
    preproc_path = join(MODELS_DIR, "preprocessor.pkl")
    joblib.dump(preprocessor, preproc_path)
    print(f"Preprocessor saved to {preproc_path}")

    # 4) Split train / test
    X_train, X_test, y_train, y_test = split(X, y)

    # 5) Creer un nouveau modele
    input_dim = X_train.shape[1]
    model = create_nn_model(input_dim)

    # 6) Entrainement du modele
    model, hist = train_model(
        model,
        X_train,
        y_train,
        X_val=X_test,
        y_val=y_test,
        epochs=40,
        batch_size=32,
        verbose=1
    )

    # 7) Evaluation rapide
    y_pred_test = model_predict(model, X_test)
    perf_test = evaluate_performance(y_test, y_pred_test)
    print("Test performance:", perf_test)

    # 8) Sauvegarder le modele
    model_path = join(MODELS_DIR, "model_2024_08.pkl")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
