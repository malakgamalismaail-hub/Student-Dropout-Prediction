
import json
import hashlib
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "dashboard_data"
BENCHMARK = ROOT / "outputs" / "benchmark"

OUTCOME_COLORS = {
    "Dropout": "#D97706",
    "Enrolled": "#64748B",
    "Graduate": "#0F766E",
}

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load project artifacts
@st.cache_resource
def load_model():
    return joblib.load(f"{BASE}/dropout_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(f"{BASE}/students.csv")

@st.cache_data
def load_results():
    comparison = pd.read_csv(f"{BASE}/model_comparison.csv")
    fairness = pd.read_csv(f"{BASE}/fairness_results.csv")
    shap_data = pd.read_csv(f"{BASE}/shap_importance.csv")
    return comparison, fairness, shap_data

@st.cache_data
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

try:
    model = load_model()
    df = load_data()
    comparison, fairness, shap_data = load_results()
    schema = load_json(BASE / "model_schema.json")
    if list(model.feature_names_in_) != schema["feature_names"] or list(model.classes_) != schema["target_classes"]:
        raise ValueError("Model and validation schema disagree.")
    if hashlib.sha256((BASE / "dropout_model.pkl").read_bytes()).hexdigest() != schema["model_sha256"]:
        raise ValueError("The saved model checksum differs from the validated model.")
except (OSError, ValueError, KeyError, AttributeError, ImportError) as exc:
    st.error(f"Unable to load the integrated project artifacts: {exc}")
    st.stop()

st.title("🎓 Explainable & Fair Student Dropout Prediction")
st.caption(
    "Big Data Analytics • Academic outcome analysis • Explainable and fairness-aware ML"
)
st.info(
    "Research prototype for educational decision support. Predictions are not "
    "guarantees of individual outcomes or a substitute for professional judgment."
)

st.sidebar.title("🎓 Student Analytics")
st.sidebar.caption("MSA University | Big Data Analytics")
st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Dataset Overview",
        "Exploratory Data Analysis",
        "Model Performance",
        "Student Prediction",
        "Explainable AI (SHAP)",
        "Fairness Analysis",
        "Big Data Performance"
    ]
)

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

if page == "Dataset Overview":

    st.header("Dataset Overview")
    st.caption("Original dataset: full academic, demographic and socioeconomic attributes. "
               "The prediction model uses a smaller feature set.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", f"{len(df):,}")
    col2.metric("Total Features", len(df.columns) - 1)
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Dataset Sample")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Target Distribution")

    target_counts = df["Target"].value_counts().reset_index()
    target_counts.columns = ["Outcome", "Students"]

    fig = px.pie(
        target_counts,
        names="Outcome",
        values="Students",
        hole=0.4,
        color="Outcome",
        color_discrete_map=OUTCOME_COLORS,
        title="Distribution of Academic Outcomes"
    )

    st.plotly_chart(fig, use_container_width=True)

    largest = target_counts.iloc[0]
    st.caption(f"The largest outcome class is {largest['Outcome']} "
               f"({largest['Students'] / len(df):.1%} of records). "
               "The outcome classes are not equally represented.")

    st.subheader("Dataset Statistics")
    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )

# --------------------------------------------------
# EDA
# --------------------------------------------------

elif page == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Academic Outcome Distribution")

    target_counts = df["Target"].value_counts().reset_index()
    target_counts.columns = ["Outcome", "Count"]

    fig = px.bar(
        target_counts,
        x="Outcome",
        y="Count",
        color="Outcome",
        color_discrete_map=OUTCOME_COLORS,
        title="Number of Students per Academic Outcome",
        text="Count"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Age Distribution")

    fig = px.histogram(
        df,
        x="Age at enrollment",
        color="Target",
        color_discrete_map=OUTCOME_COLORS,
        barmode="overlay",
        opacity=0.7,
        title="Student Age Distribution by Outcome"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("First Semester Academic Performance")

    fig = px.box(
        df,
        x="Target",
        y="Curricular units 1st sem (approved)",
        color="Target",
        color_discrete_map=OUTCOME_COLORS,
        title="Approved Units by Academic Outcome"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Gender and Academic Outcomes")

    gender_data = (
        df.groupby(["Gender", "Target"])
        .size()
        .reset_index(name="Students")
    )

    gender_data["Percentage"] = (
        gender_data["Students"] /
        gender_data.groupby("Gender")["Students"].transform("sum")
    ) * 100

    fig = px.bar(
        gender_data,
        x="Gender",
        y="Percentage",
        color="Target",
        color_discrete_map=OUTCOME_COLORS,
        barmode="group",
        title="Academic Outcome Distribution by Gender"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    col1, col2, col3 = st.columns(3)

    metrics = load_json(BASE / "final_metrics.json")
    if metrics["model_sha256"] != schema["model_sha256"]:
        st.error("The evaluation metrics refer to a different model.")
        st.stop()
    col1.metric("Final Accuracy", f"{metrics['accuracy']:.2%}")
    col2.metric("Final Macro F1", f"{metrics['macro_f1']:.2%}")
    col3.metric("5-Fold CV Macro F1", f"{metrics['cv_macro_f1']:.2%}")
    st.caption(f"Held-out evaluation: {metrics['test_samples']:,} records. " + metrics["cv_score_source"])

    st.info("Macro F1 gives each outcome class equal weight. This is important "
            "because the dataset has an imbalanced outcome distribution. "
            "The original experiment selected tuned Logistic Regression.")
    st.subheader("Model Comparison Table")
    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Macro F1": "{:.2%}"
        }),
        use_container_width=True
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=["Accuracy", "Macro F1"],
        barmode="group",
        title="Accuracy vs Macro F1"
    )

    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Final Classification Report")
    st.caption("Reproduced metrics on the original held-out test set.")
    report = load_csv(BASE / "classification_report.csv")

    st.dataframe(
        report.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Confusion Matrix")
    matrix = load_csv(BASE / "confusion_matrix.csv").set_index("Actual")
    st.dataframe(matrix, use_container_width=True)
    st.plotly_chart(px.imshow(matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index),
                               text_auto=True, color_continuous_scale="Blues",
                               labels={"x": "Predicted class", "y": "Actual class", "color": "Students"}),
                    use_container_width=True)
    st.caption("Rows are actual outcomes; columns are predictions. The Enrolled class has the lowest F1.")


# ==============================
# STUDENT PREDICTION
# ==============================

elif page == "Student Prediction":

    st.header("Student Dropout Prediction")

    prediction_mode = st.radio(
        "Choose Prediction Mode",
        ["Existing Student", "New Student"],
        horizontal=True
    )

    # Use the exact features expected by the trained model.
    feature_columns = list(model.feature_names_in_)
    preprocessor = model.named_steps["preprocessor"]
    categorical_features = list(
        next(
            columns
            for name, transformer, columns in preprocessor.transformers_
            if name == "cat"
        )
    )

    # Use training-fitted encoder categories for the categorical widgets.
    fitted_cat = preprocessor.named_transformers_["cat"]
    encoder = next((step for step in fitted_cat.named_steps.values() if hasattr(step, "categories_")), None)
    category_options = dict(zip(categorical_features, encoder.categories_)) if encoder is not None else {}

    missing_features = [feature for feature in feature_columns if feature not in df.columns]
    if missing_features:
        st.error(f"Dataset is missing required model features: {missing_features}")
        st.stop()

    st.caption(
        f"The prediction model uses {len(feature_columns)} features, "
        "excluding second-semester academic information. "
        "This is a first-semester-informed model, not an admission-time forecast."
    )


    def predict_student(student_data):
        prediction = model.predict(student_data)[0]
        probabilities = model.predict_proba(student_data)[0]
        classes = model.classes_

        st.subheader("Prediction Result")

        if prediction == "Dropout":
            st.error(f"Predicted Outcome: {prediction}")
        elif prediction == "Graduate":
            st.success(f"Predicted Outcome: {prediction}")
        else:
            st.info(f"Predicted Outcome: {prediction}")

        st.write("Prediction Probabilities (model estimates):")

        probability_df = pd.DataFrame({
            "Outcome": classes,
            "Probability": probabilities
        })

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        ).round(2)

        st.dataframe(probability_df, use_container_width=True)

        fig = px.bar(
            probability_df, x="Outcome", y="Probability", color="Outcome",
            color_discrete_map=OUTCOME_COLORS, text="Probability",
            title="Estimated probabilities by academic outcome"
        )
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Probabilities are model estimates, not verified individual risks. "
                   "Displayed percentages are rounded.")


    if prediction_mode == "Existing Student":

        heldout = load_csv(BASE / "test_students.csv")
        if not set(feature_columns + ["Original_Row_Index", "Target"]).issubset(heldout.columns) or heldout.empty:
            st.error("The held-out student file is missing required columns or rows.")
            st.stop()
        st.info(f"Select from {len(heldout):,} held-out evaluation examples, not training records.")
        student_index = st.number_input(
            "Select held-out student position", min_value=0,
            max_value=len(heldout) - 1, value=0, step=1
        )
        row = heldout.iloc[int(student_index)]
        student = heldout.iloc[[int(student_index)]].loc[:, feature_columns]
        st.caption(f"Original dataset row: {int(row['Original_Row_Index'])}")
        st.subheader("Student Information")
        st.dataframe(student, use_container_width=True)
        if st.button("Predict Student Outcome"):
            predict_student(student)
            st.write("Actual Outcome:", row["Target"])


    elif prediction_mode == "New Student":

        st.write(
            "Enter the student's information below. "
            "The model will estimate the academic outcome. Categorical fields use "
            "dataset codes; default values are illustrative, not a real student."
        )

        new_student = {}

        with st.form("new_student_form"):

            st.subheader("Enter Student Information")

            col1, col2 = st.columns(2)

            for i, feature in enumerate(feature_columns):

                series = df[feature].dropna()
                unique_values = sorted(series.unique().tolist())

                with (col1 if i % 2 == 0 else col2):

                    # Categorical features identified by the fitted preprocessor.
                    if feature in categorical_features:

                        unique_values = sorted(category_options.get(feature, unique_values))
                        default_value = series.mode().iloc[0]

                        default_index = (
                            unique_values.index(default_value)
                            if default_value in unique_values
                            else 0
                        )

                        new_student[feature] = st.selectbox(
                            feature,
                            options=unique_values,
                            index=default_index,
                            key=f"new_{i}"
                        )

                    # Integer features
                    elif pd.api.types.is_integer_dtype(series):

                        default_value = int(round(series.median()))

                        new_student[feature] = st.number_input(
                            feature,
                            value=default_value,
                            step=1,
                            key=f"new_{i}"
                        )

                    # Continuous numerical features
                    else:

                        default_value = float(series.median())

                        new_student[feature] = st.number_input(
                            feature,
                            value=default_value,
                            step=0.01,
                            format="%.4f",
                            key=f"new_{i}"
                        )

            submitted = st.form_submit_button(
                "Predict New Student",
                use_container_width=True
            )

        if submitted:

            new_student_df = pd.DataFrame(
                [new_student],
                columns=feature_columns
            )

            st.subheader("Entered Student Data")
            st.dataframe(new_student_df, use_container_width=True)

            predict_student(new_student_df)


# --------------------------------------------------
# SHAP EXPLAINABILITY
# --------------------------------------------------

elif page == "Explainable AI (SHAP)":

    st.header("Explainable AI - SHAP")

    st.write(
        "This page shows global SHAP importance for the Dropout class. "
        "Mean absolute SHAP values summarize the magnitude of contributions "
        "to the model output; they do not show direction or probability changes."
    )

    ranked_features = shap_data.sort_values("Mean_SHAP", ascending=False).head(20)
    top_features = ranked_features.sort_values("Mean_SHAP", ascending=True)

    fig = px.bar(
        top_features,
        x="Mean_SHAP",
        y="Feature",
        orientation="h",
        title="Top 20 Features Affecting Dropout Prediction"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance Table")
    st.dataframe(
        ranked_features,
        use_container_width=True
    )

    st.warning(
        "SHAP values describe model behavior and associations. "
        "They do not establish causal relationships."
    )

# --------------------------------------------------
# FAIRNESS ANALYSIS
# --------------------------------------------------

elif page == "Fairness Analysis":

    st.header("Fairness Analysis by Gender")

    col1, col2 = st.columns(2)

    fairness_summary = load_json(BASE / "fairness_summary.json")
    dp_difference = fairness_summary["demographic_parity_difference"]
    equalized_odds = fairness_summary["equalized_odds_difference"]
    col1.metric("Demographic Parity Difference", f"{dp_difference:.4f}")
    col2.metric("Equalized Odds Difference", f"{equalized_odds:.4f}")
    st.caption(f"Validated held-out group evaluation: {fairness_summary['evaluation_sample_count']:,} records. "
               "Dropout is the positive class; Enrolled and Graduate are non-Dropout.")

    st.info("Demographic parity compares predicted dropout rates. Equalized odds "
            "summarizes the larger of the true-positive and false-positive rate gaps. "
            "These gaps are descriptive findings, not proof of fairness or unfairness.")
    st.subheader("Fairness Metrics by Gender")

    st.dataframe(
        fairness.style.format({
            "Actual Dropout Rate": "{:.2%}",
            "Predicted Dropout Rate": "{:.2%}",
            "Dropout Recall (TPR)": "{:.2%}",
            "False Positive Rate (FPR)": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Actual vs Predicted Dropout Rates")

    fig = px.bar(
        fairness,
        x="Gender",
        y=[
            "Actual Dropout Rate",
            "Predicted Dropout Rate"
        ],
        barmode="group",
        title="Dropout Rates Across Gender Groups"
    )

    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("TPR and FPR Comparison")

    fig = px.bar(
        fairness,
        x="Gender",
        y=[
            "Dropout Recall (TPR)",
            "False Positive Rate (FPR)"
        ],
        barmode="group",
        title="Error Rate Comparison Across Gender Groups"
    )

    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "The observed differences indicate potential fairness "
        "concerns that require further investigation."
    )

# --------------------------------------------------
# BIG DATA PERFORMANCE
# --------------------------------------------------
elif page == "Big Data Performance":
    st.header("Big Data Performance")
    st.write("Pandas versus local PySpark on equivalent ingestion, data-quality checks, "
             "group aggregations and materialized results.")
    try:
        engine = load_csv(BENCHMARK / "engine_comparison.csv").sort_values("rows")
        scale = load_csv(BENCHMARK / "scalability_summary.csv").sort_values(["rows", "parallelism"])
        environment = load_json(BENCHMARK / "environment.json")
        validation = load_json(BENCHMARK / "validation_results.json")
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Benchmark artifacts are missing or invalid: {exc}")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("Original student records", f"{int(engine['rows'].min()):,}")
    c2.metric("Largest benchmark workload", f"{int(engine['rows'].max()):,}")
    c3.metric("Reported validated runs", f"{validation['total_runs']}")
    st.warning("Expanded 10× and 100× workloads are replicated records for computation only. "
               "They are not additional students and are not used in model training or evaluation.")
    st.subheader("Pandas versus PySpark (median runtime)")
    st.caption("Primary Spark configuration: " + ", ".join(engine['spark_master'].unique()))
    st.dataframe(engine.style.format({"rows": "{:,}", "pandas_runtime_seconds": "{:.4f}",
                                    "spark_runtime_seconds": "{:.4f}", "pandas_peak_memory_mb": "{:.2f}",
                                    "spark_peak_memory_mb": "{:.2f}", "speedup": "{:.4f}×"}), use_container_width=True)
    runtime = engine.melt(id_vars="rows", value_vars=["pandas_runtime_seconds", "spark_runtime_seconds"],
                          var_name="Engine", value_name="Seconds")
    runtime["Engine"] = runtime["Engine"].map({"pandas_runtime_seconds": "Pandas", "spark_runtime_seconds": "PySpark"})
    st.plotly_chart(px.line(runtime, x="rows", y="Seconds", color="Engine", markers=True,
                            log_x=True, log_y=True, labels={"rows": "Workload records (log scale)"},
                            title="Median runtime (seconds, log scale)"), use_container_width=True)
    st.caption("Pandas was faster at every tested workload. The result is specific to this local environment and workload; it does not establish universal superiority.")
    st.subheader("Peak memory and engine speedup")
    mem = engine.melt(id_vars="rows", value_vars=["pandas_peak_memory_mb", "spark_peak_memory_mb"],
                      var_name="Engine", value_name="Peak memory (MB)")
    mem["Engine"] = mem["Engine"].map({"pandas_peak_memory_mb": "Pandas", "spark_peak_memory_mb": "PySpark"})
    mem["Workload"] = mem["rows"].map(lambda n: f"{n:,}")
    st.plotly_chart(px.bar(mem, x="Workload", y="Peak memory (MB)", color="Engine", barmode="group"), use_container_width=True)
    st.plotly_chart(px.line(engine, x="rows", y="speedup", markers=True, log_x=True,
                            title="Engine speedup = Pandas runtime / Spark runtime",
                            labels={"rows": "Workload records", "speedup": "Speedup ratio"}), use_container_width=True)
    st.caption("A speedup ratio below 1 indicates that Spark took longer than Pandas. Memory is sampled process-tree RSS, including the Spark JVM; it is an estimate.")
    st.subheader("Spark local parallelism")
    st.plotly_chart(px.line(scale, x="rows", y="median_runtime_seconds", color="spark_master", markers=True, log_x=True,
                            labels={"rows": "Workload records", "median_runtime_seconds": "Median runtime (s)", "spark_master": "Local mode"}), use_container_width=True)
    st.dataframe(scale.style.format({"rows": "{:,}", "median_runtime_seconds": "{:.4f}", "parallelism_speedup": "{:.4f}×"}), use_container_width=True)
    st.caption("Parallelism speedup = local[1] median / selected mode median. Local threads are not physical worker machines. Increasing parallelism did not consistently reduce runtime; the reported environment had two CPU cores.")
    st.subheader("Experimental environment and evidence")
    st.write(f"{environment['execution_mode']} | Python {environment['python_version'].split()[0]} | "
             f"PySpark {environment['pyspark_version']} | Pandas {environment['pandas_version']} | "
             f"{environment['cpu_cores']} CPU cores | {environment['ram_gb']} GB RAM | "
             f"{environment['repetitions']} repetitions per configuration")
    st.write("Timing: " + environment["timing_method"])
    st.write("Memory: " + environment["memory_method"])
    st.caption("Source: Mostafa's benchmark summaries and Colab evidence. All 36 runs were reported as passing validation. "
               "The raw per-run CSV and executed notebook outputs were not included in the supplied package; these aggregate results have not been independently rerun.")
    with st.expander("Full configuration and validation summary"):
        st.json(environment)
        st.json(validation)

st.sidebar.divider()
st.sidebar.caption("Student Dropout Prediction Project")
st.sidebar.caption("Machine Learning | SHAP | Fairness | PySpark")
st.sidebar.caption("Research prototype • Phase 2")
