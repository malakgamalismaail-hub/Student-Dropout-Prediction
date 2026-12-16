# Youssef Khaled (247637) — Phase 2 handoff

MSA University | Dr. Rabab Nabawy | Explainable & Fair Student Dropout Prediction

## Contribution and preservation
Independent validation of Ahmed's original fitted tuned Logistic Regression pipeline; exact held-out split reconstruction; dashboard-ready metrics, schema and test examples; SHAP and gender-group fairness reproduction; separate performance replication and application contract/UI smoke tests. No canonical model was retrained or replaced; independent clones were fit for measurement only. Malak owns dashboard/report/presentation integration and Mostafa owns computational Spark benchmarking.

Original SHA-256 before and after: `947125945138b810add3f649de96d560e8b606e2c2e5df275d377686ada4ab7d`. See `outputs/ml_validation/protected_checksums.json` and final integration results. Original data, notebook, application, requirements, full dataset export, report and slides remain unchanged.

## Model and data
4,424 records; 36 original predictors; 30 retained (17 categorical and 13 numerical). Six second-semester variables are excluded, as is the EDA-only Age Group. Original stratified 80/20 split with seed 42 (3,539 training; 885 test). Median imputation + StandardScaler for numerical data; most-frequent imputation + OneHotEncoder(handle_unknown="ignore") for categorical data. Tuned Logistic Regression uses C=0.1, balanced class weights, lbfgs and max_iter=3000. This is a first-semester-informed prediction horizon, subject to availability of each retained feature, not an admission-time prediction.

## Report-ready evaluation
On the reconstructed held-out subset, the preserved classifier achieved accuracy 70.7345%, macro precision 67.6842%, macro recall 67.6730%, macro F1 66.7762% and weighted F1 71.9549%. Macro F1 weights all outcome classes equally and is appropriate for the imbalanced target. The tuned classifier had higher historical macro F1 than the random forest despite the latter's higher accuracy. Enrolled has the weakest F1 in the saved evaluation; its intermediate outcome may overlap with the other classes, but this is an interpretation rather than a demonstrated cause. Dropout recall 65.85% means the classifier detects that fraction of actual dropout cases, not that its individual probabilities are calibrated.

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic Regression | 0.699435 | 0.659318 |
| Random Forest | 0.725424 | 0.620158 |
| Extra Trees | 0.706215 | 0.600462 |
| Tuned Logistic Regression | 0.707345 | 0.667762 |

Model comparison provenance (per row):
- Logistic Regression: independently refitted original configuration; matches historical rounding
- Random Forest: independently refitted original configuration; matches historical rounding
- Extra Trees: independently refitted original configuration; matches historical rounding
- Tuned Logistic Regression: preserved canonical model; held-out predictions

Classification report:

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Dropout | 0.802575 | 0.658451 | 0.723404 | 284 |
| Enrolled | 0.396624 | 0.591195 | 0.474747 | 159 |
| Graduate | 0.831325 | 0.780543 | 0.805134 | 442 |

Confusion matrix (rows actual, columns predicted):

| Actual | Predicted Dropout | Predicted Enrolled | Predicted Graduate |
| --- | --- | --- | --- |
| Dropout | 187 | 67 | 30 |
| Enrolled | 25 | 94 | 40 |
| Graduate | 21 | 76 | 345 |

## SHAP methodology and results
The fitted preprocessor produced 238 transformed inputs. LinearExplainer used the first 100 transformed training rows as background and the first 300 held-out rows for explanations. The Dropout output was selected using the fitted class ordering. The maximum additivity error was 2.66e-15, validating reconstruction of the linear decision score. The highest mean absolute contribution was 0.968352 for `num__Curricular units 1st sem (approved)`. These values quantify model associations and score contributions, not direct probability changes or causal effects. The individual example is original row 1853, actual Graduate, predicted Graduate; class probabilities: {"Dropout": 0.06266040034852491, "Enrolled": 0.3395254684114289, "Graduate": 0.5978141312400462}. The waterfall explicitly explains Dropout even if the predicted class is different.

Figures: `outputs/explainability/shap_global_importance.png`, `shap_beeswarm.png`, `shap_waterfall.png`.

## Fairness methodology and results
Fairness was evaluated on the same 885 held-out cases, treating predicted Dropout as positive and Enrolled/Graduate as negative. TPR is TP/(TP+FN), FPR is FP/(FP+TN), demographic parity difference is max minus min predicted dropout rate, and equalized odds difference is the maximum of the TPR and FPR gaps. Group codes are retained as Gender 0 and Gender 1. The demographic parity difference was 0.1975, the TPR difference 0.1060, the FPR difference 0.0573, and equalized odds difference 0.1060. These gaps require investigation and do not alone establish discrimination or prove fairness. The project should be described as fairness-aware. Full-dataset group aggregation is separate from this held-out evaluation.

| Gender | Samples | Actual Dropout Rate | Predicted Dropout Rate | Dropout Recall (TPR) | False Positive Rate (FPR) |
| --- | --- | --- | --- | --- | --- |
| 0 | 570 | 0.243860 | 0.192982 | 0.604317 | 0.060325 |
| 1 | 315 | 0.460317 | 0.390476 | 0.710345 | 0.117647 |

| Gender | TN | FP | FN | TP | Samples |
| --- | --- | --- | --- | --- | --- |
| 0 | 405 | 26 | 55 | 84 | 570 |
| 1 | 150 | 20 | 42 | 103 | 315 |

## Performance experiment (new measurements)
Fresh estimator clones, original preprocessing and exact training/testing split; original estimator and grid configurations maintained. One run per operation; this is a reproducibility/performance snapshot, not a robust estimate of timing variability. Pipeline fit and prediction include preprocessing; GridSearchCV includes 50 fits plus refitting. Runtime is wall-clock perf_counter. Sampled process-tree RSS includes Python and children, may double-count shared pages and miss brief peaks; values are total process memory, not isolated incremental allocations. This is an ML experiment, not Mostafa's Pandas-versus-Spark benchmark. Do not compare numbers across different hardware as if controlled.

Execution environment: `Windows-10-10.0.26300-SP0`; 16 logical CPUs, joblib effective n_jobs(-1) 4; 15775 MiB RAM. Native thread limit 1; loky pool capped at four; forest threading may use all available logical CPUs. See `performance_environment.json` for exact versions and limits.

| model | operation | wall_seconds | peak_process_tree_rss_mib | starting_process_tree_rss_mib | rss_samples | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | pipeline_fit | 0.283092 | 144.515625 | 143.691406 | 9 | N/A | N/A |
| Logistic Regression | heldout_predict | 0.008825 | 143.792969 | 142.804688 | 2 | 0.699435 | 0.659318 |
| Random Forest | pipeline_fit | 1.952191 | 209.648438 | 143.808594 | 54 | N/A | N/A |
| Random Forest | heldout_predict | 0.076452 | 209.867188 | 209.648438 | 4 | 0.725424 | 0.620158 |
| Extra Trees | pipeline_fit | 2.183511 | 318.828125 | 209.671875 | 70 | N/A | N/A |
| Extra Trees | heldout_predict | 0.075483 | 318.820312 | 318.609375 | 4 | 0.706215 | 0.600462 |
| Tuned Logistic Regression | pipeline_fit | 0.172834 | 319.667969 | 318.625000 | 7 | N/A | N/A |
| Tuned Logistic Regression | heldout_predict | 0.007611 | 318.609375 | 318.609375 | 2 | 0.707345 | 0.667762 |
| Tuned Logistic Regression | canonical_heldout_predict | 0.007822 | 318.609375 | 318.609375 | 2 | 0.707345 | 0.667762 |
| Tuned Logistic Regression | canonical_heldout_predict_proba | 0.009884 | 318.613281 | 318.609375 | 2 | N/A | N/A |
| Tuned Logistic Regression | gridsearch_cv_including_refit | 4.323738 | 908.558594 | 318.613281 | 134 | N/A | N/A |

GridSearchCV replicated best params: `{"classifier__C": 0.1, "classifier__class_weight": "balanced", "classifier__solver": "lbfgs"}`. CV Macro F1 0.683884 (original rounded reference 0.6839). Candidate configurations 10, folds 5, CV fits 50; fresh grid held-out predictions identical to canonical: True. Canonical metric CV source: Independently rerun original GridSearchCV; historical rounded result reproduced. Canonical model preserved..

## Integration instructions for Malak
- `model_schema.json`: load the exact ordered feature list and classes; exclude Target and Original_Row_Index from predict inputs. No model replacement required.
- `final_metrics.json`: display accuracy, macro F1 and CV F1 dynamically, retaining `cv_score_source` as provenance. All score values are fractions.
- `classification_report.csv`: replace historical hardcoded classification table; format Precision, Recall and F1-score as percentages; Support is integer.
- `confusion_matrix.csv`: use Actual as row labels and Predicted ... as columns.
- `test_students.csv`: use this only for Existing Student prediction examples. Keep `students.csv` for full-dataset EDA and input options. Use held-out row position or Original_Row_Index for selection, pass only ordered `feature_names`, and show actual Target separately. Do not replace the full dataset.
- `model_comparison.csv`, `fairness_results.csv`, `shap_importance.csv`: preserve exact existing schemas. Fairness rates and model metrics are fractions. `fairness_summary.json` contains held-out group differences; `shap_importance.csv` refers to transformed features, not raw columns.
- Optional `validation/explainability.py`: `explain_dropout(model, X_train, one_row)` returns the explained class, positive/negative score contributions, base and reconstructed decision score. Training background must come from the original training split. It is not wired into app.py; integration is optional and belongs to Malak.

## Testing and reproducibility
Core notebook executed with saved outputs. Final integration checks: 20 passed. Streamlit AppTest exercised all six existing pages and both student prediction modes on the unmodified application; this is not browser visual testing or validation of future app changes. Current Existing Student mode still uses full-dataset rows until Malak integrates the new file. See `evidence/ml_validation/core_validation_results.json`, `final_integration_results.json`, `final_execution_log.txt`, and actual figures. Package versions are in `outputs/ml_validation/package_versions.txt`.

## Presentation-ready points
- 30 fitted features, 885 held-out predictions, preserved model checksum.
- Accuracy 70.73%; Macro F1 66.78%; weakest outcome Enrolled.
- SHAP verified for 300 held-out samples; top transformed feature: num__Curricular units 1st sem (approved).
- Fairness gaps: demographic parity 19.75 percentage points; equalized odds 10.60 percentage points. Fairness evaluated, not guaranteed.
- Report actual ML runtime and separate Spark results from Mostafa; do not imply these are distributed ML measurements.

## Limitations and unresolved items
- Single-institution data limits external generalization; retrospective test-set comparisons may bias model selection if used to select the final model. No external validation, calibration or fairness mitigation claimed.
- Predictions are educational decision support, not automated authority over students. No causal claim from SHAP. Gender gaps must be interpreted with base rates and context.
- One run per operation; hardware-specific timing and approximate RSS. Browser screenshots, if needed, should be collected from the actual local application; no artificial screenshots provided.
- Malak must integrate the new artifacts, then test her updated dashboard and final report/presentation. Official rubric not separately verified in this workflow.
- No historical metric or grid parameter discrepancies detected at the configured rounding tolerance.

## Reproduce
Activate the Python 3.11 validation environment; install `validation/requirements-validation.txt` and `validation/requirements-ui.txt` with compatible dependencies. Execute `Model_Explainability_Validation.ipynb` with the registered kernel, then run `python validation/finalize_youssef.py` from project root. See `validation/FINAL_README.md`. The archive manifest identifies exact project-relative artifacts.
