from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_performance(y_true, y_pred):
    """
    Calcule MSE, MAE, R2 et renvoie un dictionnaire de résultats.
    """

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {'MSE': mse, 'MAE': mae, 'R2': r2}
