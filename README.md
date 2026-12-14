# Explainable & Fair Student Dropout Prediction

Big Data Analytics — Phase 2 | Faculty of Computer Science, MSA University  
Supervisor: Dr. Rabab Nabawy

## Overview

This educational decision-support research prototype analyzes academic, demographic and socioeconomic data to predict three student outcomes: Dropout, Enrolled and Graduate. It combines exploratory analysis, PySpark aggregations, scikit-learn classification, SHAP explanations, group-level fairness evaluation and an interactive Streamlit dashboard.

## Team

- Ahmed Walid — original machine learning implementation
- Mostafa Mohamed — Big Data processing and scalability experiments
- Youssef Khaled — model validation, explainability and fairness
- Malak Gamal — dashboard, integration, testing and documentation

The roles describe the current work allocation; final contributions will be confirmed in the technical report.

## Dataset

Source: [UCI Machine Learning Repository — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).

The supplied dataset contains 4,424 records, 36 input attributes and one target. The original CSV is semicolon-separated. The three classes contain 1,421 Dropout, 794 Enrolled and 2,209 Graduate records. The prediction model excludes six second-semester attributes and uses 30 inputs. The full dataset is retained for exploratory analysis.

## Run the dashboard (Windows PowerShell)

Python 3.12 is the current dashboard development environment. Use the team's verified `requirements.txt`; the supplied model was serialized with scikit-learn 1.6.1.

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

Open `http://localhost:8501`. Keep `dashboard_data/` next to `app.py`. Load only trusted model artifacts supplied by the project team.

The dashboard currently provides Dataset Overview, Exploratory Data Analysis, Model Performance, Student Prediction, Explainable AI (SHAP), and Fairness Analysis.

## Pipeline

```text
Original CSV
  |-- Pandas: data checks and exploratory analysis
  |-- PySpark: data processing and analytical aggregations
  `-- scikit-learn: preprocessing, training and evaluation
        |-- SHAP explainability
        `-- Group-level fairness evaluation
                  |
           Exported model and analytical artifacts
                  |
             Streamlit dashboard
```

Spark is used for analytical processing; model training is performed by scikit-learn, not Spark MLlib.

## Existing model results

Historical results from the supplied executed notebook and model comparison CSV:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 69.94% | 65.93% |
| Random Forest | 72.54% | 62.02% |
| Extra Trees | 70.62% | 60.05% |
| Tuned Logistic Regression | 70.73% | 66.78% |

The original experiment uses a stratified 80/20 split with random seed 42, and GridSearchCV with five-fold stratified cross-validation and Macro F1 scoring. The selected model is tuned Logistic Regression. These are historical results, not a new execution or independent validation.

## Current project files

```text
app.py
requirements.txt
data.csv
Student_Dropout_Prediction (1).ipynb
dashboard_data/
    dropout_model.pkl
    students.csv
    model_comparison.csv
    fairness_results.csv
    shap_importance.csv
outputs/
    spark_gender_analysis.csv
    spark_performance_analysis.csv
    spark_target_distribution.csv
```

The existing technical report and presentation are also included in the original project. Additional benchmark and validation notebooks, evidence, and final documentation will be added after team integration.

## Reproduce the original research

1. Open `Student_Dropout_Prediction (1).ipynb` in Google Colab.
2. Upload the supplied `data.csv` to `/content/data.csv`.
3. Follow the original preprocessing, EDA, training, evaluation, SHAP, fairness and PySpark analysis cells in order. Install the notebook's research dependencies in that environment.
4. Preserve the original executed notebook and artifacts. Run experiments in a separate copy. In particular, the notebook's old application-generation/export cells should not overwrite the corrected standalone `app.py` or the canonical model artifacts.
5. Record package versions, execution environment, actual outputs and any differences from the historical results.

The original notebook contains Colab-specific paths; the corrected standalone dashboard uses project-relative paths.

## Limitations and integration status

The real dataset is relatively small for Big Data scalability evaluation. Separate computational benchmarking and independent model validation are in progress; no new measurements are claimed here. Replicated workloads, if used, must be labeled as computational benchmarks, not additional real students, and must not be used to inflate prediction-quality results.

Model explanations represent associations, not causal effects. Group fairness metrics do not prove that the model is fair. The model should not be used as the sole basis for decisions affecting students. Its generalization beyond the source dataset has not been established.

This README is an interim development version. Update it with verified benchmark and validation instructions, actual evidence paths and final contribution details before submission.
