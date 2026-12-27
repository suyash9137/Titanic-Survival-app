import joblib
import pandas as pd
import streamlit as st

# Page setup
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

# Must match the exact column order used during training in Project 4
FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# Header
st.title("🚢 Titanic Survival Predictor")
st.write(
    "Adjust the passenger details below to estimate their survival probability "
    "using a Decision Tree model trained on the historical Titanic dataset."
)

# Input widgets in a clean 2-column layout
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Ticket Class",
        options=[1, 2, 3],
        format_func=lambda x: {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}[x]
    )
    sex = st.radio("Sex", options=["female", "male"], horizontal=True)

with col2:
    age = st.slider("Age (years)", min_value=1, max_value=80, value=28)
    fare = st.slider("Ticket Fare (USD)", min_value=0.0, max_value=500.0, value=32.0, step=1.0)

st.divider()

# Prediction button
if st.button("Predict Survival", type="primary", use_container_width=True):
    # Basic input validation
    if age <= 0 or fare < 0:
        st.warning("Please enter a valid age and non-negative fare.")
        st.stop()

    # Load cached model with friendly error handling
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Model file (`model.joblib`) not found. Please make sure it is in the same folder as `app.py`.")
        st.stop()
    except Exception as e:
        st.error(f"Could not load the model. Please check package versions. Details: {e}")
        st.stop()

    # Build a 1-row DataFrame in the exact training feature order
    sex_encoded = 1 if sex == "female" else 0
    input_df = pd.DataFrame([[pclass, sex_encoded, age, fare]], columns=FEATURES)

    # Predict probability of survival (class 1)
    survival_prob = float(model.predict_proba(input_df)[0][1])
    outcome_label = "Likely Survived" if survival_prob >= 0.5 else "Unlikely to Survive"

    # Display result
    st.metric(label="Estimated Survival Probability", value=f"{survival_prob:.1%}", delta=outcome_label)
    st.progress(survival_prob)

    # Required explanation / disclaimer caption
    st.caption(
        "Model note: This prediction comes from a Scikit-Learn Decision Tree (`max_depth=4`) "
        "trained on the historical Titanic passenger dataset. It is an educational exercise, not real-world advice."
    )