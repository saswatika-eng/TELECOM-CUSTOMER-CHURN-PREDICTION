import streamlit as st
import pickle
import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


# Load model & columns
model = pickle.load(open("model.sav", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="Churn Prediction", layout="wide")

st.title("📊 Telecom Customer Churn Prediction")
st.markdown("---")
st.header("📈 Project Insights & Visualizations")

st.write("Fill the details below to predict whether customer will churn.")

# ----------- INPUTS ------------ #

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72)

    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"])

    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    online_sec = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"])
    device = st.selectbox("Device Protection", [
                          "Yes", "No", "No internet service"])
    tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

with col2:
    tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    movies = st.selectbox("Streaming Movies", [
                          "Yes", "No", "No internet service"])

    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    payment = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    monthly = st.number_input("Monthly Charges", min_value=0.0)
    total = st.number_input("Total Charges", min_value=0.0)

# ----------- TENURE FIX ------------ #


def get_tenure_group(tenure):
    if tenure <= 12:
        return "1 - 12"
    elif tenure <= 24:
        return "13 - 24"
    elif tenure <= 36:
        return "25 - 36"
    elif tenure <= 48:
        return "37 - 48"
    elif tenure <= 60:
        return "49 - 60"
    else:
        return "61 - 72"


tenure_group = get_tenure_group(tenure)

# ----------- DATA PROCESSING ------------ #

# Create empty input
input_dict = {col: 0 for col in columns}

# Numerical
input_dict["SeniorCitizen"] = senior
input_dict["MonthlyCharges"] = monthly
input_dict["TotalCharges"] = total

# One-hot encoding function


def set_val(feature, value):
    col_name = f"{feature}_{value}"
    if col_name in input_dict:
        input_dict[col_name] = 1


# Apply encoding
set_val("gender", gender)
set_val("Partner", partner)
set_val("Dependents", dependents)
set_val("PhoneService", phone)
set_val("MultipleLines", multiple)
set_val("InternetService", internet)
set_val("OnlineSecurity", online_sec)
set_val("OnlineBackup", online_backup)
set_val("DeviceProtection", device)
set_val("TechSupport", tech)
set_val("StreamingTV", tv)
set_val("StreamingMovies", movies)
set_val("Contract", contract)
set_val("PaperlessBilling", paperless)
set_val("PaymentMethod", payment)

# 👉 FIX: tenure_group encoding
set_val("tenure_group", tenure_group)

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# ----------- PREDICTION ------------ #

if st.button("🔍 Predict"):
    st.subheader("📊 Data Insights")

    # 1. Churn Distribution
    st.write("Churn Distribution")
    st.bar_chart(df['Churn'].value_counts())

    # 2. Contract vs Churn
    st.write("Contract vs Churn")
    contract_churn = pd.crosstab(df['Contract'], df['Churn'])
    st.bar_chart(contract_churn)

    # 3. Gender vs Churn
    st.write("Gender vs Churn")
    gender_churn = pd.crosstab(df['gender'], df['Churn'])
    st.bar_chart(gender_churn)

    # 4. Monthly Charges Distribution
    st.write("Monthly Charges Distribution")
    st.line_chart(df['MonthlyCharges'])
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer will STAY")

    st.subheader("Input Data Preview")
    st.dataframe(input_df)
