# brewml/report/report_generator.py
from jinja2 import Template

class ReportGenerator:
    def __init__(self, template_path="brewml/report/markdown_template.md"):
        with open(template_path) as f:
            self.template = Template(f.read())

    def generate(self, metrics, artifacts=None, output_path="model_report.md"):
        artifacts = artifacts or {}
        report = self.template.render(metrics=metrics, artifacts=artifacts)
        with open(output_path, "w") as f:
            f.write(report)
        return output_path
