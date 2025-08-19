# 📊 Model Report - brew-ml-utils

**Run ID**: {{ artifacts.run_id }}  
**Model**: {{ artifacts.model_name }}  
**Date**: {{ artifacts.date }}  

---

## 🔹 Performance Metrics
{% for k, v in metrics.items() %}
- **{{ k }}**: {{ "%.4f"|format(v) }}
{% endfor %}

---

## 🔹 Artifacts
{% for name, path in artifacts.items() %}
- {{ name }}: ![]({{ path }})
{% endfor %}
