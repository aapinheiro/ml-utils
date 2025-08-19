import shap 
from .agnostic_based_explainer import BaseShap

class ShapKernelExplainer(BaseShap):
    """
    Classe para calcular valores SHAP usando o método Kernel SHAP.
    É um método model-agnostic que pode ser usado com qualquer modelo.
    """

    def __init__(self, model, X_train):
        super().__init__(model, X_train)
        self.explainer = None

    def explain(self, X):
        """
        Calcula os valores SHAP para as instâncias fornecidas.
        """
        if self.explainer is None:
            from shap import KernelExplainer
            self.explainer = KernelExplainer(self.model.predict, self.X_train)

        shap_values = self.explainer.shap_values(X)
        return shap_values

