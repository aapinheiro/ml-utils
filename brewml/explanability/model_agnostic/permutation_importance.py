import seaborn as sns 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .agnostic_based_explainer import AgnosticBaseExplainer
from sklearn.inspection import permutation_importance

class PermutationImportanceExplainer(AgnosticBaseExplainer):
    
    def explain(self, model, X_train, y_train, scoring_metric='accuracy',random_state=42):
        
        result = permutation_importance(
            model, 
            X_train, 
            y_train, 
            n_repeats=30, 
            random_state=random_state, 
            scoring=scoring_metric
        )

        self.X_train = X_train
        self.y_train = y_train
        self.importances_mean = result.importances_mean
        self.importances_std = result.importances_std
        self.feature_names = self.X_train.columns
        
        pass 
    
    def generate_plots(self):
        
        # Criar DataFrame com as importâncias
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance Mean": self.importances_mean,
            "Importance Std": self.importances_std
        }).sort_values(by="Importance Mean", ascending=False)
        
        # Setting the aesthetic style of the plots
        sns.set_theme(style="whitegrid", palette="flare", font=".SF NS Mono")
        plt.figure(figsize=(10, 6))

        # Criar gráfico de barras horizontal
        ax = sns.barplot(
            data=importance_df, 
            x="Importance Mean", 
            y="Feature", 
            palette='flare', 
            hue="Feature", 
        )

        for container in ax.containers:
            ax.bar_label(container, fontsize=10, fmt="%.3f")

        plt.title("** Permutation Importance **")
        plt.xlabel("Importance Mean")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()