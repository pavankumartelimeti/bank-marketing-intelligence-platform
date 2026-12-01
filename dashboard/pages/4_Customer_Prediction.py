"""Page 4 - Customer Prediction. Talks to FastAPI over HTTP (the model is NOT loaded here)."""
import plotly.graph_objects as go
import requests
import streamlit as st

from dash_utils import API_URL, MONTH_ORDER, api_health, setup

setup("Customer Prediction")
ok, model_name = api_health()
with st.sidebar:
    st.markdown(f"**API:** {'🟢 online' if ok else '🔴 offline'}  \n`{API_URL}`")
    if ok:
        st.caption(f"Model: {model_name}")
if not ok:
    st.error("The prediction API is not reachable. Start it in another terminal:\n\n"
             "`python -m uvicorn api.main:app --port 8000`")

with st.form("customer_form"):
    st.markdown("Enter what is known about the customer **before** the call (call duration is deliberately not used).")
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 18, 100, 35)
    job = c1.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                               "self-employed", "services", "student", "technician", "unemployed", "unknown"], index=4)
    marital = c1.selectbox("Marital status", ["married", "single", "divorced"])
    education = c1.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], index=2)
    balance = c2.number_input("Average yearly balance (EUR)", -100000, 1000000, 1500, step=100)
    default = c2.selectbox("Credit in default?", ["no", "yes"])
    housing = c2.selectbox("Housing loan?", ["no", "yes"])
    loan = c2.selectbox("Personal loan?", ["no", "yes"])
    contact = c3.selectbox("Contact method", ["cellular", "telephone", "unknown"])
    month = c3.selectbox("Month of contact", MONTH_ORDER, index=4)
    day = c3.number_input("Day of month", 1, 31, 15)
    campaign = c3.number_input("Contacts in this campaign", 1, 100, 1)
    c4, c5, c6 = st.columns(3)
    previously = c4.checkbox("Contacted in a previous campaign?", value=False)
    previous = c5.number_input("Previous contacts", 0, 300, 0, disabled=not previously)
    pdays = c6.number_input("Days since previous contact", 1, 1000, 90, disabled=not previously)
    poutcome = c4.selectbox("Previous campaign outcome", ["unknown", "failure", "other", "success"])
    submitted = st.form_submit_button("Predict subscription", type="primary")

if submitted:
    payload = {"age": int(age), "job": job, "marital": marital, "education": education, "default": default,
               "balance": int(balance), "housing": housing, "loan": loan, "contact": contact, "day": int(day),
               "month": month, "campaign": int(campaign), "pdays": int(pdays) if previously else -1,
               "previous": max(int(previous), 1) if previously else 0, "poutcome": poutcome}
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
        if resp.status_code == 200:
            res = resp.json()
            p = res["subscription_probability"]
            left, right = st.columns([1, 1])
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                         title={"text": "Subscription probability"},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f77b4"},
                                                "threshold": {"line": {"color": "red", "width": 3},
                                                              "value": res["decision_threshold"] * 100}}))
            left.plotly_chart(fig, width="stretch")
            right.metric("Predicted subscription", res["prediction_label"].upper())
            right.metric("Priority tier", res["priority_tier"])
            right.caption(f"Red line = decision threshold ({res['decision_threshold']:.2f}), tuned on training data. "
                          f"Model: {res['model_name']}.")
            (st.success if res["priority_tier"] == "High" else st.info if res["priority_tier"] == "Medium" else st.warning)(
                res["recommendation"])
            with st.expander("Request sent to API"):
                st.json(payload)
        elif resp.status_code == 422:
            st.error("The API rejected the input:")
            for e in resp.json().get("errors", []):
                st.write(f"- **{e['field']}**: {e['message']}")
        else:
            st.error(f"API error {resp.status_code}: {resp.text[:200]}")
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
