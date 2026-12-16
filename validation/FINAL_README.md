# Final validation — Youssef Khaled (247637)
Run from the repository root, on feature/youssef-ml-validation, in the Python 3.11 validation environment after the core notebook passes.

PowerShell:

```powershell
python -m pip install -c validation/requirements-validation.txt -r validation/requirements-ui.txt
python -m pip check
python validation/finalize_youssef.py
```

The script fits separate original estimator configurations for timing; never saves a replacement model. It measures total grid search including refit and uses the original data split. It runs actual Streamlit AppTest checks on the unchanged dashboard and generates a handoff plus a strictly allowlisted integration ZIP. One measured run per operation; process-tree RSS is approximate. If the UI step fails after the benchmark completed, repair the dependency/problem and run `python validation/finalize_youssef.py --skip-benchmark` to reuse the real results. Do not use skip mode if no completed performance results exist. Do not bypass a failed assertion. If package versions cannot resolve, inspect the error before changing the environment.

Actual screenshots can be placed in evidence/ml_validation/ as PNGs. Afterward run `python validation/finalize_youssef.py --package-only` to include them. The executed core notebook, figures and JSON/logs provide genuine reproducibility evidence; no simulated screenshots are generated.

Verify `evidence/ml_validation/final_integration_results.json`, `outputs/ml_validation/performance_results.json`, `handoff/Youssef_Handoff.md` and `Youssef_Integration_Package.zip`. The ZIP intentionally excludes the protected original model, dataset, original notebook, app, report, presentation and virtual environment. Do not commit the ZIP itself; stage individual files after review. The UI tests cover page execution, not visual browser rendering or later changes by Malak.
