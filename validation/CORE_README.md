# Youssef core validation package
Extract to the repository root on feature/youssef-ml-validation. This archive contains no original or replacement model, data, application, report or presentation. The notebook must be executed on your local Python 3.11/scikit-learn 1.6.1 environment. It reproduces the original held-out split and checks existing comparison, SHAP and fairness CSVs against independently calculated results before exporting new artifacts. A failed assertion is a blocker, not a reason to change the reference values. Do not commit until the core notebook and subsequent benchmark/integration work pass.

Run from repository root (PowerShell, activated .venv):

```powershell
python -m ipykernel install --sys-prefix --name youssef-validation --display-name "Youssef Validation"
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=youssef-validation --ExecutePreprocessor.timeout=600 Model_Explainability_Validation.ipynb
Get-Content evidence/ml_validation/core_validation_results.json
git status --short
```

The core run is not the final handoff; runtime, memory, final integration tests, report-ready documentation and manifest are subsequent work.
