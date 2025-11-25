import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))




import numpy as np
from modules.evaluate import evaluate_performance

def test_evaluate_performance_basic():
    y_true = np.array([10000, 15000, 20000])
    y_pred = np.array([11000, 14000, 21000])

    perf = evaluate_performance(y_true, y_pred)

    assert "MSE" in perf
    assert "MAE" in perf
    assert "R2" in perf

    # vérifications simples
    assert perf["MSE"] >= 0
    assert perf["MAE"] >= 0
    assert -1.0 <= perf["R2"] <= 1.0
