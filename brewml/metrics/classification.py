import pandas as pd
import numpy as np

from .base_metrics import BaseMetrics
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    log_loss,
    classification_report,
    confusion_matrix
)


class ClassificationMetrics(BaseMetrics):
    """
    Classe para cálculo de métricas de avaliação de modelos de classificação.
    Suporta problemas binários e multiclasse.
    """

    def evaluate(
        self,
        y_true: pd.DataFrame,
        y_pred: pd.DataFrame,
        y_prob=None
    ):
        """
        Calcula métricas específicas de classificação.
        """
        # Conversão segura para array
        y_true = np.ravel(y_true)
        y_pred = np.ravel(y_pred)

        # Inicializa resultados básicos
        self.results = {
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="weighted"),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
        }

        # ROC AUC e Log Loss, se disponível y_prob
        if y_prob is not None:
            try:
                self.results["roc_auc"] = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average="weighted"
                )
            except Exception as e:
                self.results["roc_auc"] = None

            try:
                self.results["log_loss"] = log_loss(y_true, y_prob)
            except Exception:
                self.results["log_loss"] = None
        else:
            self.results["roc_auc"] = None
            self.results["log_loss"] = None

        # Confusion matrix e classification report
        self.results["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
        self.results["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True
        )

    def get_results(self):
        """
        Retorna o dicionário de métricas já calculadas.
        """
        return self.results
