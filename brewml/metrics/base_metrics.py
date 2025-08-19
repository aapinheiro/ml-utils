from abc import ABC, abstractmethod

class BaseMetrics(ABC):
    def __init__(self):
        self.results = {}

    @abstractmethod
    def evaluate(self, y_true, y_pred, y_prob=None):
        """Calcula métricas específicas (classificação, regressão etc.)"""
        pass

    def get_results(self):
        """Retorna o dicionário de métricas já calculadas"""
        return self.results