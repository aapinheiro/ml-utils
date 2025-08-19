from abc import ABC, abstractmethod

class AgnosticBaseExplainer(ABC):
    def __init__(self):
        self.explanations = {}

    @abstractmethod
    def explain(self, model, feature_names=None, save_path=None):
        pass

    def get_explanations(self):
        return self.explanations