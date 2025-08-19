from abc import ABC, abstractmethod

class BaseModelReport(ABC):
    def __init__(self, model, X_train, X_test, y_train, y_test):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.metrics = {}
        self.artifacts = {}

    @abstractmethod
    def evaluate(self):
        """Calcula métricas de performance"""
        pass

    @abstractmethod
    def explain(self):
        """Gera explicabilidade (ex.: SHAP, importâncias)"""
        pass

    def generate_report(self, generator):
        """Usa o ReportGenerator para gerar o markdown"""
        return generator.generate(self.metrics, self.artifacts)
