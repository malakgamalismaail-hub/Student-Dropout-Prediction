# Explainable & Fair Student Dropout Prediction

CS455 — Big Data and Analytics, Phase 2 | MSA University, Faculty of Computer Science  
Supervisor: Dr. Rabab Nabawy

## Overview

An educational decision-support research prototype for predicting three academic outcomes (Dropout, Enrolled and Graduate). The system combines Pandas exploratory analysis, local PySpark analytical processing and scalability benchmarking, scikit-learn classification, SHAP explanations, group-level fairness evaluation, and a Streamlit dashboard. It evaluates fairness but does not guarantee fairness.

## Team

| Member | ID | Contribution |
|---|---|---|
| Ahmed Walid | 245559 | Original ML preprocessing, model training, tuning and evaluation |
| Mostafa Mohamed | 249141 | Spark processing, computational benchmarking and scalability |
| Youssef Khaled | 247637 | Independent model validation, SHAP, fairness and reproducibility |
| Malak Gamal | 247419 | Dashboard, application testing, integration, architecture, report and presentation |

## Dataset

[UCI Predict Students' Dropout and Academic Success (dataset 697)](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), CC BY 4.0. The semicolon-separated original `data.csv` has 4,424 student records, 36 predictors and one target. Class distribution: 1,421 Dropout, 794 Enrolled and 2,209 Graduate. The model uses 30 predictors, excluding six second-semester variables. The original full dataset is retained for EDA.

## Launch the dashboard (Windows PowerShell)

Use Python 3.12 for the dashboard and the team's `requirements.txt` (the original model uses scikit-learn 1.6.1). From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`. If using an existing environment, skip the creation and installation steps. Load only the trusted model artifact distributed by the team. The app checks the model SHA-256 against the validation schema. No retraining or Spark execution is needed to view the saved dashboard results.

Seven sections: Dataset Overview, Exploratory Data Analysis, Model Performance, Student Prediction, Explainable AI (SHAP), Fairness Analysis and Big Data Performance. Existing Student mode uses the 885 held-out evaluation records; New Student mode uses the fitted model's 30 ordered features.

## Architecture

The original CSV feeds independent Pandas EDA, PySpark analytics and scikit-learn ML workflows. The fitted ML pipeline feeds evaluation, SHAP and fairness analysis. The separate benchmarking workflow compares equivalent Pandas and local Spark operations. All workflows export artifacts consumed by Streamlit. Spark is not used for model training. See `documentation/Final_System_Architecture.png`.

## Validated ML results

The original stratified 80/20 split uses seed 42 (3,539 training records; 885 testing records). Numerical preprocessing: median imputation and StandardScaler. Categorical preprocessing: most-frequent imputation and OneHotEncoder. GridSearchCV uses five stratified folds and Macro F1; the tuned Logistic Regression uses C=0.1, balanced class weights and lbfgs.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 69.94% | 65.93% |
| Random Forest | 72.54% | 62.02% |
| Extra Trees | 70.62% | 60.05% |
| Tuned Logistic Regression | 70.73% | 66.78% |

The independent validation reproduced the original rounded metrics and CV Macro F1 (68.39%) without replacing the canonical saved model. Macro F1 gives equal weight to the three outcome classes. Dropout recall is 65.85%; Enrolled F1 is 47.47%. The confusion matrix, class metrics and feature schema are in `dashboard_data/`.

SHAP LinearExplainer used 100 training background rows and 300 held-out explanation rows. First-semester approved units had the largest mean absolute contribution to the Dropout decision score (approximately 0.96835). SHAP does not establish causality or direct changes in probability. Held-out fairness evaluation found a demographic parity gap of 19.75 percentage points and an equalized odds gap of 10.60 percentage points. These gaps warrant investigation, not a claim of guaranteed fairness.

## Big Data benchmarking

Mostafa's supplied Colab summary reports 36 validated runs, three repetitions per engine/workload/configuration. Expanded workloads are replicated records for computational benchmarking only, not additional real students. Median wall-clock seconds:

| Records | Pandas | Spark local[1] | Spark local[2] | Spark local[4] |
|---:|---:|---:|---:|---:|
| 4,424 | 0.048294 | 31.427617 | 32.969895 | 31.039750 |
| 44,240 | 0.227103 | 34.455469 | 35.058292 | 35.818712 |
| 442,400 | 2.158552 | 48.018672 | 50.241319 | 54.202530 |

Reported environment: Google Colab Linux, Python 3.13.18, Pandas 2.2.3, PySpark 4.0.1, Java 21, two CPU cores and 12.67 GB RAM. The measured operation covers ingestion, quality checks, group aggregations and materialization of small results. Memory is estimated from sampled process-tree RSS, including the JVM. Engine speedup is Pandas runtime divided by Spark runtime. Pandas was faster on all tested workloads; Spark's overhead and limited local resources matter. The local execution modes are not separate physical worker machines. These results do not establish a universal performance ranking.

Evidence limitation: the supplied package contains grouped benchmark results, charts, concise logs and Colab screenshots, but not the original raw 36-run CSV or executed notebook outputs. The reported aggregate measurements were not independently rerun during integration.

## Project structure

- `app.py`, `requirements.txt` — standalone dashboard and dependencies.
- `data.csv`, `Student_Dropout_Prediction (1).ipynb` — original research data and executed notebook.
- `dashboard_data/` — original model, full dataset and validated ML/fairness/SHAP artifacts.
- `Model_Explainability_Validation.ipynb`, `validation/` — independent validation workflow and instructions.
- `notebooks/Student_Dropout_Big_Data_Benchmark.ipynb`, `scripts/benchmark_runner.py` — benchmark workflow.
- `outputs/` — analysis, validation and benchmark results.
- `handoff/` — teammate methodology, provenance and integration notes.
- `evidence/` — dashboard screenshots, ML validation and benchmark evidence.
- `documentation/` — final technical report, presentation and system architecture.

## Reproduce the research

Run experiments in a separate copy of the project so the canonical model, original notebook, dashboard and supplied results are not overwritten.

1. Original analysis: open `Student_Dropout_Prediction (1).ipynb` in Colab, upload `data.csv` to `/content/data.csv`, and follow the original cells. Do not let old application-generation/export cells overwrite the standalone app or canonical artifacts.
2. Independent ML validation: use Python 3.11 and the separate `validation/requirements-validation.txt` and `validation/requirements-ui.txt` environments as documented in `validation/FINAL_README.md`. Execute `Model_Explainability_Validation.ipynb` with its kernel and run `python validation/finalize_youssef.py` from the project root. See `handoff/Youssef_Handoff.md` for details.
3. Benchmark: use a separate Linux/Colab environment with Java, PySpark, Pandas and psutil, following `handoff/Mostafa_Handoff.md` and the benchmark notebook. From a separate working copy run `python scripts/benchmark_runner.py --data data.csv --workloads 1,10,100 --repetitions 3 --spark`. New measurements are hardware-dependent; retain the original supplied evidence and do not overwrite it. Consult the original handoff for output conventions before importing new results into the dashboard.

## Limitations

This is a single-institution retrospective dataset and a first-semester-informed model, not an admission-time prediction system. Generalization, probability calibration and fairness mitigation are not established. Historical test-set comparisons may bias model selection. Replicated workloads test computational behavior only. The prototype is not intended to make automated high-stakes decisions about students.
