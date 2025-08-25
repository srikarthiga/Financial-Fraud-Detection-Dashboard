import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import smtplib
from email.message import EmailMessage

# --- Email Configuration ---
EMAIL_ADDRESS = "srikarthiga4@gmail.com"         # Your Gmail
EMAIL_PASSWORD = "ngpsdwrhmgyqxvmy"              # App Password (not real password)
ALERT_RECEIVER = "srikarthiga7@gmail.com"        # Where alerts go

def send_email_alert(subject, body):
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = EMAIL_ADDRESS
    msg['To'] = ALERT_RECEIVER
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.send_message(msg)
    except Exception as e:
        st.error(f"Failed to send email: {e}")

# --- Load Model ---
model = pickle.load(open('fraud_model.pkl', 'rb'))

# --- Streamlit UI ---
st.set_page_config(page_title="Financial Fraud Detection", layout="centered")
st.title("💳 Financial Fraud Detection Dashboard")

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🔍 Manual Entry", "📂 Upload CSV", "📊 Visual Dashboard"])

# --- Tab 1: Manual Entry ---
with tab1:
    st.subheader("🔍 Predict a Transaction")

    step = st.number_input("Step", min_value=0)
    type_ = st.selectbox("Type", ['TRANSFER', 'CASH_OUT'])
    amount = st.number_input("Amount", min_value=0.0)
    oldbalanceOrg = st.number_input("Old Balance Origin", min_value=0.0)
    newbalanceOrig = st.number_input("New Balance Origin", min_value=0.0)

    if st.button("Predict"):
        input_dict = {
            'step': step,
            'type': 1 if type_ == 'TRANSFER' else 0,
            'amount': amount,
            'oldbalanceOrg': oldbalanceOrg,
            'newbalanceOrig': newbalanceOrig
        }

        input_df = pd.DataFrame([input_dict])
        st.write("🔍 Input Data")
        st.dataframe(input_df)

        try:
            prediction = model.predict(input_df)[0]

            if prediction == 1:
                st.error("🚨 Transaction is Fraudulent")
                send_email_alert(
                    subject="🚨 Fraud Alert Detected!",
                    body=f"A fraudulent transaction was detected:\n\n{input_df.to_string(index=False)}"
                )
            else:
                st.success("✅ Transaction is Legitimate")
        except ValueError as e:
            st.error(f"Prediction Error: {e}")

# --- Tab 2: Upload CSV ---
with tab2:
    st.subheader("📂 Batch CSV Prediction")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file:
        data = pd.read_csv(uploaded_file)

        # Handle categorical 'type'
        if 'type' in data.columns:
            data['type'] = data['type'].map({'TRANSFER': 1, 'CASH_OUT': 0})

        feature_cols = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig']

        if all(col in data.columns for col in feature_cols):
            X = data[feature_cols]
            predictions = model.predict(X)
            data['Prediction'] = ['Fraud' if p == 1 else 'Legit' for p in predictions]

            st.success("✅ Prediction Complete!")
            st.dataframe(data)

            # Alert if any frauds
            frauds = data[data['Prediction'] == 'Fraud']
            if not frauds.empty:
                send_email_alert(
                    subject="🚨 Batch Fraud Alerts Detected!",
                    body=f"The following transactions were flagged as fraud:\n\n{frauds.to_string(index=False)}"
                )

            csv = data.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")
        else:
            st.error("❌ Uploaded file must contain: step, type, amount, oldbalanceOrg, newbalanceOrig")

# --- Tab 3: Visual Dashboard ---
with tab3:
    st.subheader("📊 Visual Representation")

    if 'data' in locals() and 'Prediction' in data.columns:
        fraud_count = data['Prediction'].value_counts()
        col1, col2 = st.columns(2)

        with col1:
            st.write("🔸 Fraud vs Legit Count")
            st.bar_chart(fraud_count)

        with col2:
            st.write("🔸 Fraud Distribution")
            fig, ax = plt.subplots()
            ax.pie(fraud_count, labels=fraud_count.index, autopct='%1.1f%%', startangle=90, colors=['red', 'green'])
            ax.axis('equal')
            st.pyplot(fig)
    else:
        st.info("📂 Please upload a CSV in the second tab to view charts.")
