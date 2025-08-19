import pandas as pd
import numpy as np

from .base_metrics import BaseMetrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
)


class RegressionMetrics(BaseMetrics):
    """
    Classe para calcular métricas de avaliação de modelos de regressão.
    """

    def _mape(self, y_true, y_pred):
        """
        Mean Absolute Percentage Error.
        Ignora divisões por zero.
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        non_zero = y_true != 0
        if np.any(non_zero):
            return np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100
        else:
            return np.nan  # ou 0.0, dependendo da preferência

    def _smape(self, y_true, y_pred):
        """
        Symmetric Mean Absolute Percentage Error.
        Evita problemas com zero.
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
        non_zero = denominator != 0
        if np.any(non_zero):
            return np.mean(np.abs(y_true[non_zero] - y_pred[non_zero]) / denominator[non_zero]) * 100
        else:
            return np.nan

    def evaluate(
        self,
        y_true: pd.DataFrame,
        y_pred: pd.DataFrame,
    ):
        """
        Calcula métricas específicas de regressão.
        """
        self.results = {
            "mae": mean_absolute_error(y_true, y_pred),
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": mean_squared_error(y_true, y_pred, squared=False),
            "median_ae": median_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "mape": self._mape(y_true, y_pred),
            "smape": self._smape(y_true, y_pred),
        }

    def get_results(self):
        """
        Retorna o dicionário de métricas já calculadas.
        """
        return self.results
