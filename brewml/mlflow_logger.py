import mlflow 

class MLflowlogger:
    def __init__(self, run=None):
        """
        Inicializa o logger do MLflow.
        Se run for None, cria um novo run.
        """
        if run is None:
            self.run = mlflow.start_run()
        else:
            self.run = run

        def log_report(self, report_path):
            """
            Registra o relatório no MLflow.
            """
            mlflow.log_artifact(report_path)

        def log_artifact(self, artifact_path):
            """
            Registra um artefato no MLflow.
            """
            for path in artifact_path:
                mlflow.log_artifact(path)