
import streamlit as st
import pandas as pd

from src.prediction_service import (
    predict_patient,
    get_feature_importance
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Healthcare Dashboard",
    page_icon="🏥",
    layout="wide"
)

# ---------------- CUSTOM DASHBOARD STYLING ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main headings */
h1, h2, h3 {
    color: #17324D;
    font-weight: 700;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #142D4E;
}

[data-testid="stSidebar"] * {
    color: white;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #087E8B;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #06616B;
    color: white;
}

/* Dataframes and tables */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #DCE5EF;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏥 HealthAI")
st.sidebar.write("Predictive Healthcare Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Prediction",
        "Model Explainability",
        "About"
    ]
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("AI-Powered Predictive Healthcare Dashboard")

    st.write(
        "An educational machine learning project "
        "for exploring heart disease predictions."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Input Features", "13")

    with col2:
        st.metric("Prediction Classes", "2")

    with col3:
        st.metric("Model Status", "Ready")

    st.subheader("Project Overview")

    st.write("""
    This dashboard uses a trained machine learning pipeline
    to generate educational predictions based on 13 input
    features.

    Navigate to Patient Prediction to enter sample values
    and explore the model output.
    """)

# ---------------- PATIENT PREDICTION ----------------

elif page == "Patient Prediction":

    st.title("Patient Prediction")

    st.write("Enter the following sample patient information.")

    with st.form("patient_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", 1, 120, 59)
            sex = st.selectbox("Sex", [0, 1])
            cp = st.selectbox("Chest Pain Type (cp)", [1, 2, 3, 4])
            trestbps = st.number_input(
                "Resting Blood Pressure", 50, 250, 138
            )
            chol = st.number_input(
                "Cholesterol", 50, 700, 271
            )
            fbs = st.selectbox(
                "Fasting Blood Sugar (fbs)", [0, 1]
            )
            restecg = st.selectbox(
                "Resting ECG (restecg)", [0, 1, 2]
            )

        with col2:
            thalach = st.number_input(
                "Maximum Heart Rate", 50, 250, 182
            )
            exang = st.selectbox(
                "Exercise Induced Angina (exang)", [0, 1]
            )
            oldpeak = st.number_input(
                "Oldpeak", 0.0, 10.0, 0.0, step=0.1
            )
            slope = st.selectbox("Slope", [1, 2, 3])
            ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3])
            thal = st.selectbox("Thal", [3, 6, 7])

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        patient = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:
            result = predict_patient(patient)

            st.session_state["prediction_result"] = result
            st.session_state["patient_input"] = patient

        except Exception as e:
            st.error(f"Prediction error: {e}")

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        st.divider()
        st.subheader("Prediction Results")

        if result["prediction"] == 1:
            st.warning("Model output: Class 1")
        else:
            st.success("Model output: Class 0")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Class 0 Probability",
                f'{result["class_0_probability"] * 100:.2f}%'
            )

        with col2:
            st.metric(
                "Class 1 Probability",
                f'{result["class_1_probability"] * 100:.2f}%'
            )

        st.subheader("Probability Distribution")

        probability_data = pd.DataFrame({
            "Class": ["Class 0", "Class 1"],
            "Probability": [
                result["class_0_probability"],
                result["class_1_probability"]
            ]
        })

        st.bar_chart(
            probability_data.set_index("Class")
        )

        st.caption(result["notice"])

        with st.expander("View submitted patient inputs"):
            st.json(st.session_state["patient_input"])

# ---------------- MODEL EXPLAINABILITY ----------------

elif page == "Model Explainability":

    st.title("Model Explainability")

    st.write(
        "Explore which input features influence overall "
        "model performance using permutation importance."
    )

    try:
        importance = get_feature_importance()

        st.subheader("Feature Importance")

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Feature Importance Chart")

        chart_data = importance.set_index("Feature")[
            "Importance_Mean"
        ].sort_values()

        st.bar_chart(chart_data)

    except Exception as e:
        st.error(f"Could not load feature importance: {e}")

# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.title("About This Project")

    st.write("""
    **Project:** AI-Powered Predictive Healthcare Dashboard

    **Technology Stack:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Matplotlib and Seaborn

    **Machine Learning:**
    The project uses a trained classification pipeline
    to explore heart disease dataset predictions.
    """)

    st.warning("""
    Important Disclaimer:

    This application is developed for educational and
    academic purposes only. Its predictions are not
    medical diagnoses or clinically validated risk estimates.

    Do not use this application to make medical decisions.
    Consult a qualified healthcare professional for medical advice.
    """)
