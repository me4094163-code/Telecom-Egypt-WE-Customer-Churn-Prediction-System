import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Telecom Egypt (WE) | Churn Predictor",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Telecom Egypt (WE) — Customer Churn Prediction")
st.markdown(
    "Enter subscriber details below to estimate churn risk via the FastAPI ML service."
)

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

    with col2:
        st.subheader("Subscribed Services")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines_opts = (
            ["No", "Yes"] if phone_service == "Yes" else ["No phone service"]
        )
        multiple_lines = st.selectbox("Multiple Lines", multiple_lines_opts)

        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )
        net_opts = (
            ["No", "Yes"] if internet_service != "No" else ["No internet service"]
        )
        online_security = st.selectbox("Online Security", net_opts)
        online_backup = st.selectbox("Online Backup", net_opts)
        device_protection = st.selectbox("Device Protection", net_opts)
        tech_support = st.selectbox("Tech Support", net_opts)
        streaming_tv = st.selectbox("Streaming TV", net_opts)
        streaming_movies = st.selectbox("Streaming Movies", net_opts)

    with col3:
        st.subheader("Contract & Billing")
        contract = st.selectbox(
            "Contract Type", ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly Charges (EGP / USD)", min_value=0.0, max_value=500.0, value=70.0, step=0.5
        )
        default_total = round(monthly_charges * tenure, 2)
        total_charges = st.number_input(
            "Total Charges", min_value=0.0, max_value=50000.0, value=default_total, step=1.0
        )

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "tenure": int(tenure),
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()

        prob = result["churn_probability"]
        risk = result["risk_level"]
        label = result["churn_label"]

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Prediction", label)
        m2.metric("Churn Probability", f"{prob * 100:.1f}%")
        m3.metric("Risk Tier", risk)

        st.progress(prob)

        if risk == "High":
            st.error(
                "High churn risk detected. Recommended action: Offer a discounted 1-year contract upgrade, bundle Tech Support/Online Security, or assign proactive retention outreach."
            )
        elif risk == "Medium":
            st.warning(
                "Moderate churn risk. Recommended action: Send loyalty quota bonus or encourage switching to automatic payment."
            )
        else:
            st.success(
                "Low churn risk. Subscriber profile indicates strong retention."
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not reach the FastAPI server at http://127.0.0.1:8000. Start it first with: uvicorn api:app --reload"
        )
    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")
        