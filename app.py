import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Fraud Detection Model", layout="centered")

st.title("Financial Fraud Detection System")
st.write("Enter transaction detalils to analyse fraud risk")

@st.cache_resource
def load_model():
    with open("Random_forest_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

with st.form("Prediction_form"):
    st.subheader("Transaction Information")

    transaction_type = st.selectbox(
        "Transaction Type",
        ['CASH_OUT','PAYMENT','CASH_IN','TRANSFER','DEBIT']
    )
    amount = st.number_input("Amount", value=None, placeholder="Type amount (e.g., 5000.50)")
    oldbalanceOrg = st.number_input("Old Balance (Sender)", value=None, placeholder="Type old balance")
    newbalanceOrig = st.number_input("New Balance (Sender)", value=None, placeholder="Type new balance")
    oldbalanceDest = st.number_input("Old Balance (Receiver)", value=None, placeholder="Type old balance")
    newbalanceDest = st.number_input("New Balance (Receiver)", value=None, placeholder="Type new balance")

    submit = st.form_submit_button("Predict")

if submit:
    balancediffOrig = newbalanceOrig - oldbalanceOrg
    balancediffDest = newbalanceDest - oldbalanceDest

    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": newbalanceDest,
        "newbalanceDest": newbalanceDest,
        "balancediffOrig": balancediffOrig,
        "balancediffDest": balancediffDest
    }])

    probab = model.predict_proba(input_data)
    fraud_probab = probab[0][1]

    custom_threshold = 0.25
    isFraud = 1 if fraud_probab >= custom_threshold else 0

    st.subheader("Result")
    if isFraud == 1:
        st.error(f"This transaction may be FRAUD! (Fraud Probability: {fraud_probab:.2%})")
    else:
        st.success(f"✅Safe: This transaction is Legitimate. (Fraud Probability: {fraud_probab:.2%})")
