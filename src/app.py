import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Churn Predictor", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "models" / "xgb_churn.joblib")
    with open(ROOT / "models" / "meta.json") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, meta, explainer


model, meta, explainer = load_artifacts()
COLUMNS = meta["feature_columns"]
THRESHOLD = meta["threshold"]


def build_row(i):
    """Turn the form answers into the exact 30 columns the model was trained on."""
    row = {c: 0.0 for c in COLUMNS}

    row["SeniorCitizen"] = 1.0 if i["senior"] == "Yes" else 0.0
    row["tenure"] = float(i["tenure"])
    row["MonthlyCharges"] = float(i["monthly"])
    row["TotalCharges"] = float(i["total"])
    row["gender_Male"] = 1.0 if i["gender"] == "Male" else 0.0
    row["Partner_Yes"] = 1.0 if i["partner"] == "Yes" else 0.0
    row["Dependents_Yes"] = 1.0 if i["dependents"] == "Yes" else 0.0
    row["PhoneService_Yes"] = 1.0 if i["phone"] == "Yes" else 0.0

    # Multiple lines depends on phone service
    if i["phone"] == "No":
        row["MultipleLines_No phone service"] = 1.0
    elif i["multiple"] == "Yes":
        row["MultipleLines_Yes"] = 1.0

    # Internet: DSL is the baseline (all zeros)
    if i["internet"] == "Fiber optic":
        row["InternetService_Fiber optic"] = 1.0
    elif i["internet"] == "No":
        row["InternetService_No"] = 1.0

    # Add-on services depend on having internet
    for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]:
        if i["internet"] == "No":
            row[f"{name}_No internet service"] = 1.0
        elif i[name] == "Yes":
            row[f"{name}_Yes"] = 1.0

    # Contract: month-to-month is the baseline
    if i["contract"] == "One year":
        row["Contract_One year"] = 1.0
    elif i["contract"] == "Two year":
        row["Contract_Two year"] = 1.0

    row["PaperlessBilling_Yes"] = 1.0 if i["paperless"] == "Yes" else 0.0

    # Payment: bank transfer (automatic) is the baseline
    pay_map = {
        "Credit card (automatic)": "PaymentMethod_Credit card (automatic)",
        "Electronic check": "PaymentMethod_Electronic check",
        "Mailed check": "PaymentMethod_Mailed check",
    }
    if i["payment"] in pay_map:
        row[pay_map[i["payment"]]] = 1.0

    # Same columns, same order as training
    return pd.DataFrame([row])[COLUMNS].astype(float)


st.title("Customer Churn Predictor")
st.caption("Enter a customer's details to see their churn risk and what drives it.")

with st.form("customer"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with c2:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online security", ["No", "Yes"])
        OnlineBackup = st.selectbox("Online backup", ["No", "Yes"])
        DeviceProtection = st.selectbox("Device protection", ["No", "Yes"])
        TechSupport = st.selectbox("Tech support", ["No", "Yes"])
        StreamingTV = st.selectbox("Streaming TV", ["No", "Yes"])
        StreamingMovies = st.selectbox("Streaming movies", ["No", "Yes"])

    with c3:
        st.subheader("Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0, step=0.5)
        total = st.number_input("Total charges", 0.0, 10000.0, 840.0, step=10.0)

    submitted = st.form_submit_button(
        "Predict churn risk", type="primary", use_container_width=True
    )

if submitted:
    inputs = dict(
        gender=gender, senior=senior, partner=partner, dependents=dependents,
        tenure=tenure, phone=phone, multiple=multiple, internet=internet,
        OnlineSecurity=OnlineSecurity, OnlineBackup=OnlineBackup,
        DeviceProtection=DeviceProtection, TechSupport=TechSupport,
        StreamingTV=StreamingTV, StreamingMovies=StreamingMovies,
        contract=contract, paperless=paperless, payment=payment,
        monthly=monthly, total=total,
    )
    X_row = build_row(inputs)
    proba = float(model.predict_proba(X_row)[0, 1])
    flagged = proba >= THRESHOLD

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Churn probability", f"{proba:.1%}")
    m2.metric("Decision", "At risk" if flagged else "Likely to stay",
              help=f"Customers at or above {THRESHOLD:.0%} are flagged.")

    st.subheader("Why the model says this")
    sv = explainer(X_row)
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    st.pyplot(plt.gcf())
    plt.close("all")
    st.caption("Red bars push the risk up, blue bars push it down. "
               "This explains what the model relies on, not what causes churn.")

# ---- end of app.py ----