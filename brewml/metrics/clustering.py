import pandas as pd
import numpy as np

from .base_metrics import BaseMetrics
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    fowlkes_mallows_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

class ClusteringMetrics(BaseMetrics):
    """
    Classe para avaliação de modelos de clustering.
    Suporta métricas supervisionadas (com y_true) e não supervisionadas (sem y_true).
    """

    def evaluate(self, y_true=None, y_pred=None, X=None):
        """
        Calcula métricas de clustering.

        Parâmetros:
        - y_true: rótulos verdadeiros (opcional)
        - y_pred: rótulos preditos pelo algoritmo de clustering (obrigatório)
        - X: dados originais usados no clustering (obrigatório para métricas internas)
        """

        if y_pred is None:
            raise ValueError("y_pred (rótulos do clustering) é obrigatório.")

        y_pred = np.ravel(y_pred)

        # Supervisionadas (se y_true disponível)
        if y_true is not None:
            y_true = np.ravel(y_true)
            self.results.update({
                "adjusted_rand_score": adjusted_rand_score(y_true, y_pred),
                "normalized_mutual_info": normalized_mutual_info_score(y_true, y_pred),
                "adjusted_mutual_info": adjusted_mutual_info_score(y_true, y_pred),
                "homogeneity": homogeneity_score(y_true, y_pred),
                "completeness": completeness_score(y_true, y_pred),
                "v_measure": v_measure_score(y_true, y_pred),
                "fowlkes_mallows": fowlkes_mallows_score(y_true, y_pred),
            })

        # Não supervisionadas
        if X is not None:
            self.results.update({
                "silhouette_score": silhouette_score(X, y_pred),
                "calinski_harabasz": calinski_harabasz_score(X, y_pred),
                "davies_bouldin": davies_bouldin_score(X, y_pred),
            })

    def get_results(self):
        return self.results
