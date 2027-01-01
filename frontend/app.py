import requests
import streamlit as st


st.set_page_config(page_title="Bad Debt Prediction")
st.title("Customer Bad Debt Prediction")
st.caption("Look up a customer and view the MLflow challenger model prediction.")
st.info(
    "This page shows a model estimate from the project's historical data. "
    "It is not a standalone credit decision."
)

API_URL = "http://127.0.0.1:8000"

with st.form("customer_lookup"):
    customer_id = st.text_input("Customer ID")
    submitted = st.form_submit_button("Check customer")

if submitted:
    if not customer_id.strip():
        st.error("Enter a customer ID.")
    else:
        try:
            response = requests.post(
                f"{API_URL.rstrip('/')}/predict-customer",
                json={"customer_id": customer_id.strip()},
                timeout=30,
            )
            try:
                result = response.json()
            except ValueError:
                st.error(f"Backend returned HTTP {response.status_code} without JSON.")
                st.code(response.text or "The response body was empty.")
            else:
                if not response.ok:
                    st.error(result.get("detail", "Prediction request failed."))
                else:
                    st.subheader(f"Customer: {result['customer_id']}")
                    st.metric("Predicted outcome", result["predicted_label"])
                    st.metric("Estimated Bad probability", f"{result['bad_probability']:.1%}")
                    st.caption(
                        f"MLflow model: {result['registered_model']}@"
                        f"{result['model_alias']} (version {result['model_version']})"
                    )
        except requests.RequestException as exc:
            st.error(f"Could not reach the FastAPI backend: {exc}")
