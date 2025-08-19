import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .tree_based_explainer import TreeBaseExplainer

class FeatureImportanceExplainer(TreeBaseExplainer):

    def explain(self, model, X_train):
        """
        Calcula a importância das features usando o atributo nativo do modelo.
        """

        self.importances = model.feature_importances_
        self.feature_names = X_train.columns

    def generate_plots(self):
        """
        Gera o gráfico de importância das features com seaborn.
        """
        # Criar DataFrame com as importâncias
        importance_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": self.importances
        }).sort_values(by="Importance", ascending=False)

        # Estilo
        sns.set_theme(style="whitegrid", palette="flare", font=".SF NS Mono")

        # Criar gráfico
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(
            data=importance_df, 
            x="Importance", 
            y="Feature", 
            palette='flare'
        )

        # Adicionar rótulos
        for container in ax.containers:
            ax.bar_label(container, fontsize=10, fmt="%.3f")

        plt.title("** Feature Importance **")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()
