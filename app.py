import streamlit as st
import pandas as pd
import joblib
import pickle as pk

# -----------------------------
# Load model and scaler
# -----------------------------
model = joblib.load('model.joblib')          # Load trained Logistic Regression model
scaler = pk.load(open('scaler.pkl', 'rb'))   # Load pre-fitted scaler

# -----------------------------
# Streamlit app header
# -----------------------------
st.title("🏦 Loan Approval Prediction App")
st.write("Enter applicant details below to predict loan approval outcome.")

# -----------------------------
# Input form
# -----------------------------
st.subheader("Applicant Details")

no_of_dependents = st.number_input("Number of Dependents", min_value=0, step=1)
education_input = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed_input = st.selectbox("Self Employed", ["No", "Yes"])
income_annum = st.number_input("Annual Income (₹)", min_value=0)
loan_amount = st.number_input("Loan Amount (₹)", min_value=0)
loan_term = st.number_input("Loan Term (in months)", min_value=0)
cibil_score = st.number_input("CIBIL Score", min_value=300, max_value=900, step=1)
Assets = st.number_input("Assets Value (₹)", min_value=0)

# -----------------------------
# Preprocess categorical inputs
# -----------------------------
education = 1 if education_input == "Graduate" else 0
self_employed = 1 if self_employed_input == "Yes" else 0

# -----------------------------
# Prediction button
# -----------------------------
if st.button("🔍 Predict Loan Approval"):
    try:
        # Create input dataframe
        input_data = pd.DataFrame([[
            no_of_dependents, education, self_employed,
            income_annum, loan_amount, loan_term,
            cibil_score, Assets
        ]], columns=[
            'no_of_dependents', 'education', 'self_employed',
            'income_annum', 'loan_amount', 'loan_term',
            'cibil_score', 'Assets'
        ])

        # Scale input features
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_scaled)

        # Display result
        result = "✅ Approved" if prediction[0] == 1 else "❌ Rejected"
        st.success(f"**Loan Prediction:** {result}")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
