
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path

BASE = Path(__file__).resolve().parent / "dashboard_data"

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

model = load_model()
df = load_data()
comparison, fairness, shap_data = load_results()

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
        "Fairness Analysis"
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

    final_result = comparison.loc[
        comparison["Model"] == "Tuned Logistic Regression"
    ].iloc[0]

    col1.metric("Final Accuracy", f"{final_result['Accuracy']:.2%}")
    col2.metric("Final Macro F1", f"{final_result['Macro F1']:.2%}")
    col3.metric("5-Fold CV Macro F1", "68.39%")

    st.caption(
        "Accuracy and Macro F1 are loaded from the saved model comparison "
        "results. Cross-validation F1 is from the original training experiment."
    )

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
    st.caption("Historical classification report from the original training experiment.")

    report = pd.DataFrame({
        "Class": ["Dropout", "Enrolled", "Graduate"],
        "Precision": [0.80, 0.40, 0.83],
        "Recall": [0.66, 0.59, 0.78],
        "F1-score": [0.72, 0.47, 0.81]
    })

    st.dataframe(
        report.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}"
        }),
        use_container_width=True
    )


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

        st.warning("These examples come from the full dataset and may include training "
                   "records. They demonstrate functionality, not independent test performance.")
        student_index = st.number_input(
            "Select Student Index",
            min_value=0,
            max_value=len(df) - 1,
            value=0,
            step=1
        )

        student = df.iloc[[int(student_index)]][feature_columns]

        st.subheader("Student Information")
        st.dataframe(student, use_container_width=True)

        if st.button("Predict Student Outcome"):
            predict_student(student)

            st.write(
                "Actual Outcome:",
                df.iloc[int(student_index)]["Target"]
            )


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

    dp_difference = (
        fairness["Predicted Dropout Rate"].max()
        - fairness["Predicted Dropout Rate"].min()
    )
    tpr_difference = (
        fairness["Dropout Recall (TPR)"].max()
        - fairness["Dropout Recall (TPR)"].min()
    )
    fpr_difference = (
        fairness["False Positive Rate (FPR)"].max()
        - fairness["False Positive Rate (FPR)"].min()
    )
    equalized_odds = max(tpr_difference, fpr_difference)

    col1.metric("Demographic Parity Difference", f"{dp_difference:.4f}")
    col2.metric("Equalized Odds Difference", f"{equalized_odds:.4f}")

    st.caption(
        "Fairness differences are calculated directly from the saved "
        "group-level evaluation results."
    )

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

st.sidebar.divider()
st.sidebar.caption("Student Dropout Prediction Project")
st.sidebar.caption("Machine Learning | SHAP | Fairness | PySpark")
st.sidebar.caption("Research prototype • Phase 2")
