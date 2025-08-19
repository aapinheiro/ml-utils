from .base_model_report import BaseModelReport
from brewml.metrics.classification import ClassificationMetrics
from ..explanability.feature_importance import FeatureImportanceExplainer
from ..explanability.model_agnostic.permutation_importance import PermutationImportanceExplainer
from ..explanability.model_agnostic.kernel_shap import ShapKernelExplainer

class ClassificationReport(BaseModelReport):
    def evaluate(self):
        metrics_calc = ClassificationMetrics()
        self.metrics = metrics_calc.evaluate(self.y_test, self.model.predict(self.X_test), self.model.predict_proba(self.X_test))
        return self.metrics

    def explain(self):
        feature_explainer = FeatureImportanceExplainer()
        shap_explainer = ShapKernelExplainer()
        path = feature_explainer.explain(self.model, self.X_test.columns)
        self.artifacts["Feature Importance"] = path
        return path
    
    def generate_report(self, generator):
        return super().generate_report(generator)