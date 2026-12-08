import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path
import sqlite3

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "customer_churn_model.pkl"
SCALER_PATH = APP_DIR / "customer_churn_scaler.pkl"

FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "gender_Male", "Partner_Yes", "Dependents_Yes", "PhoneService_Yes",
    "MultipleLines_No phone service", "MultipleLines_Yes",
    "InternetService_Fiber optic", "InternetService_No",
    "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
    "OnlineBackup_No internet service", "OnlineBackup_Yes",
    "DeviceProtection_No internet service", "DeviceProtection_Yes",
    "TechSupport_No internet service", "TechSupport_Yes",
    "StreamingTV_No internet service", "StreamingTV_Yes",
    "StreamingMovies_No internet service", "StreamingMovies_Yes",
    "Contract_One year", "Contract_Two year", "PaperlessBilling_Yes",
    "PaymentMethod_Credit card (automatic)",
    "PaymentMethod_Electronic check", "PaymentMethod_Mailed check"
]

# The supplied StandardScaler was fitted on these THREE columns only.
# SeniorCitizen and the 26 one-hot encoded columns must remain unscaled.
SCALER_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
DB_PATH = APP_DIR / "churn_prediction_history.db"


def init_history_db():
    """Create the local history database if it does not already exist."""
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                tenure_months INTEGER NOT NULL,
                contract TEXT NOT NULL,
                monthly_charges REAL NOT NULL,
                prediction TEXT NOT NULL,
                churn_probability REAL
            )
        """)


def save_prediction(record):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            INSERT INTO predictions
            (prediction_date, tenure_months, contract, monthly_charges, prediction, churn_probability)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record["Date & Time"], record["Tenure (Months)"], record["Contract"],
            record["Monthly Charges"], record["Prediction"], record["Churn Probability (%)"]
        ))


def load_prediction_history():
    with sqlite3.connect(DB_PATH) as connection:
        return pd.read_sql_query("""
            SELECT prediction_date AS 'Date & Time',
                   tenure_months AS 'Tenure (Months)',
                   contract AS 'Contract',
                   monthly_charges AS 'Monthly Charges',
                   prediction AS 'Prediction',
                   churn_probability AS 'Churn Probability (%)'
            FROM predictions ORDER BY id DESC
        """, connection)


def clear_prediction_history():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DELETE FROM predictions")


@st.cache_resource
def load_files():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def align_for_model(data: pd.DataFrame, model) -> pd.DataFrame:
    """Return exactly the feature columns/order the fitted model expects."""
    model_count = getattr(model, "n_features_in_", len(FEATURES))
    model_names = getattr(model, "feature_names_in_", None)

    if model_names is not None:
        expected = list(model_names)
        missing = [name for name in expected if name not in data.columns]
        if missing:
            raise ValueError(
                "The model expects feature columns that the app does not create: "
                + ", ".join(missing)
            )
        return data.reindex(columns=expected)

    if model_count != len(FEATURES):
        raise ValueError(
            f"Your saved Logistic Regression model expects {model_count} features, "
            f"but this app prepares {len(FEATURES)}. The model must be retrained "
            "with the same 30 encoded features used by this application."
        )
    return data.reindex(columns=FEATURES)


def scale_customer(data: pd.DataFrame, scaler) -> pd.DataFrame:
    """Scale the exact three numeric columns used when the supplied scaler was fitted.

    The classifier still receives all 30 features. Only tenure,
    MonthlyCharges, and TotalCharges are transformed.
    """
    result = data.copy()
    scaler_names = getattr(scaler, "feature_names_in_", None)
    scaler_count = getattr(scaler, "n_features_in_", None)

    if scaler_names is not None:
        scale_columns = list(scaler_names)
    else:
        # The supplied scaler is known to have been fitted on these columns.
        if scaler_count != len(SCALER_FEATURES):
            raise ValueError(
                f"Scaler expects {scaler_count} features, but its fitted column "
                "names are unavailable. Recreate the scaler from the training data."
            )
        scale_columns = SCALER_FEATURES

    missing = [name for name in scale_columns if name not in result.columns]
    if missing:
        raise ValueError("Scaler columns missing from customer data: " + ", ".join(missing))

    if scaler_count is not None and len(scale_columns) != scaler_count:
        raise ValueError(
            f"Scaler metadata has {len(scale_columns)} column names, "
            f"but the scaler was fitted with {scaler_count} features."
        )

    # This check is intentional: for this project the scaler should transform
    # exactly three columns, while the Logistic Regression model uses 30.
    if scale_columns != SCALER_FEATURES:
        raise ValueError(
            "The scaler's fitted columns do not match this project's expected "
            f"three numeric columns. Found: {scale_columns}"
        )

    result.loc[:, scale_columns] = scaler.transform(result[scale_columns])
    return result


if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        "Model/scaler file not found. Place customer_churn_model.pkl and "
        "customer_churn_scaler.pkl in the same folder as app.py."
    )
    st.stop()

try:
    loaded_model, loaded_scaler = load_files()
except Exception as error:
    st.error(f"Could not load the saved model/scaler: {error}")
    st.stop()

model_count = getattr(loaded_model, "n_features_in_", None)
scaler_count = getattr(loaded_scaler, "n_features_in_", None)
if model_count is not None and model_count != len(FEATURES):
    st.error(
        f"Your saved model expects {model_count} features, but this application "
        f"creates {len(FEATURES)}. The model file must be retrained using the "
        "30-feature training dataset. Changing app.py alone cannot safely alter "
        "a model's learned coefficients."
    )
    st.stop()
scaler_names = getattr(loaded_scaler, "feature_names_in_", None)
if scaler_names is not None:
    actual_scaler_features = list(scaler_names)
else:
    actual_scaler_features = SCALER_FEATURES if scaler_count == len(SCALER_FEATURES) else []

if scaler_count != len(SCALER_FEATURES) or actual_scaler_features != SCALER_FEATURES:
    st.error(
        "The supplied scaler does not match the expected three numeric columns "
        "(tenure, MonthlyCharges, TotalCharges). Do not fit or apply it to all "
        "30 model features. Recreate the scaler from the original training data."
    )
    st.stop()

init_history_db()

st.title("📊 Customer Churn Prediction System")
st.caption("Estimate whether a telecommunications customer may leave or remain with a company.")
st.divider()

page = st.sidebar.radio("Navigation", ["Make a Prediction", "Dashboard & History"])
st.sidebar.caption("Model: Logistic Regression")
st.sidebar.caption("Model input: 30 encoded features")
st.sidebar.caption("Scaler transforms: 3 numeric features")

if page == "Make a Prediction":
    st.header("Enter Customer Information")

    with st.form("customer_form"):
        st.subheader("Personal Information")
        c1, c2, c3, c4 = st.columns(4)
        gender = c1.selectbox("Gender", ["Female", "Male"])
        senior = c2.selectbox("Senior Citizen", ["No", "Yes"])
        partner = c3.selectbox("Has Partner?", ["No", "Yes"])
        dependents = c4.selectbox("Has Dependents?", ["No", "Yes"])

        st.divider()
        st.subheader("Account Information")
        c1, c2, c3 = st.columns(3)
        tenure = c1.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
        monthly_charges = c2.number_input("Monthly Charges", min_value=0.0, value=70.0, step=1.0)
        total_charges = c3.number_input("Total Charges", min_value=0.0, value=840.0, step=1.0)

        st.divider()
        st.subheader("Internet and Phone Services")
        c1, c2 = st.columns(2)
        phone_service = c1.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = (
            c1.selectbox("Multiple Lines", ["No", "Yes"])
            if phone_service == "Yes" else "No phone service"
        )
        internet_service = c1.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

        if internet_service == "No":
            online_security = online_backup = device_protection = "No"
            tech_support = streaming_tv = streaming_movies = "No"
            c2.info("No internet service: internet-related options are set to No.")
        else:
            online_security = c2.selectbox("Online Security", ["No", "Yes"])
            online_backup = c2.selectbox("Online Backup", ["No", "Yes"])
            device_protection = c2.selectbox("Device Protection", ["No", "Yes"])
            tech_support = c2.selectbox("Tech Support", ["No", "Yes"])
            streaming_tv = c2.selectbox("Streaming TV", ["No", "Yes"])
            streaming_movies = c2.selectbox("Streaming Movies", ["No", "Yes"])

        st.divider()
        st.subheader("Contract and Payment Information")
        c1, c2, c3 = st.columns(3)
        contract = c1.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = c2.selectbox("Paperless Billing", ["No", "Yes"])
        payment_method = c3.selectbox(
            "Payment Method",
            ["Bank transfer (automatic)", "Credit card (automatic)",
             "Electronic check", "Mailed check"]
        )
        predict_button = st.form_submit_button("🔍 Predict Customer Churn", use_container_width=True)

    if predict_button:
        customer_data = {
            "SeniorCitizen": int(senior == "Yes"),
            "tenure": float(tenure),
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
            "gender_Male": int(gender == "Male"),
            "Partner_Yes": int(partner == "Yes"),
            "Dependents_Yes": int(dependents == "Yes"),
            "PhoneService_Yes": int(phone_service == "Yes"),
            "MultipleLines_No phone service": int(phone_service == "No"),
            "MultipleLines_Yes": int(multiple_lines == "Yes"),
            "InternetService_Fiber optic": int(internet_service == "Fiber optic"),
            "InternetService_No": int(internet_service == "No"),
            "OnlineSecurity_No internet service": int(internet_service == "No"),
            "OnlineSecurity_Yes": int(online_security == "Yes"),
            "OnlineBackup_No internet service": int(internet_service == "No"),
            "OnlineBackup_Yes": int(online_backup == "Yes"),
            "DeviceProtection_No internet service": int(internet_service == "No"),
            "DeviceProtection_Yes": int(device_protection == "Yes"),
            "TechSupport_No internet service": int(internet_service == "No"),
            "TechSupport_Yes": int(tech_support == "Yes"),
            "StreamingTV_No internet service": int(internet_service == "No"),
            "StreamingTV_Yes": int(streaming_tv == "Yes"),
            "StreamingMovies_No internet service": int(internet_service == "No"),
            "StreamingMovies_Yes": int(streaming_movies == "Yes"),
            "Contract_One year": int(contract == "One year"),
            "Contract_Two year": int(contract == "Two year"),
            "PaperlessBilling_Yes": int(paperless_billing == "Yes"),
            "PaymentMethod_Credit card (automatic)": int(payment_method == "Credit card (automatic)"),
            "PaymentMethod_Electronic check": int(payment_method == "Electronic check"),
            "PaymentMethod_Mailed check": int(payment_method == "Mailed check")
        }

        customer_df = pd.DataFrame([customer_data], columns=FEATURES)

        try:
            model_input = align_for_model(customer_df, loaded_model)
            scaled_customer = scale_customer(model_input, loaded_scaler)
            prediction = int(loaded_model.predict(scaled_customer)[0])

            churn_probability = None
            if hasattr(loaded_model, "predict_proba"):
                probabilities = loaded_model.predict_proba(scaled_customer)[0]
                classes = list(loaded_model.classes_)
                if 1 in classes:
                    churn_probability = float(probabilities[classes.index(1)])

            result_text = "Likely to Leave" if prediction == 1 else "Likely to Stay"
            st.session_state.latest_result = {
                "prediction": prediction,
                "probability": churn_probability,
                "features": scaled_customer.copy()
            }
            history_record = {
                "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Tenure (Months)": int(tenure),
                "Contract": contract,
                "Monthly Charges": float(monthly_charges),
                "Prediction": result_text,
                "Churn Probability (%)": round(churn_probability * 100, 2)
                    if churn_probability is not None else None
            }
            save_prediction(history_record)
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
            st.info(
                "This application sends all 30 encoded features to Logistic Regression "
                "and scales only tenure, MonthlyCharges, and TotalCharges. If this "
                "error persists, check that the two .pkl files are the matching files "
                "from the same training run and are beside app.py."
            )

    if "latest_result" in st.session_state:
        result = st.session_state.latest_result
        st.divider()
        st.header("Prediction Result")
        if result["prediction"] == 1:
            st.error("⚠️ LIKELY TO LEAVE")
            st.write("This customer is predicted to leave. Consider suitable retention strategies.")
        else:
            st.success("✅ LIKELY TO STAY")
            st.write("This customer is predicted to remain with the company.")

        if result["probability"] is not None:
            p = result["probability"]
            a, b = st.columns(2)
            a.metric("Probability of Customer Leaving", f"{p * 100:.2f}%")
            b.metric("Probability of Customer Staying", f"{(1 - p) * 100:.2f}%")
            st.progress(p)

            st.subheader("Suggested Retention Action")
            if p >= 0.70:
                st.warning("High churn risk: contact the customer promptly, investigate service concerns, and consider a tailored retention offer.")
            elif p >= 0.40:
                st.info("Moderate churn risk: check customer satisfaction, explain suitable plans, and monitor usage or billing concerns.")
            else:
                st.success("Low churn risk: maintain good service quality and continue regular customer engagement.")

        with st.expander("View Processed Customer Features"):
            st.dataframe(result["features"], use_container_width=True)
        st.caption("Probabilities are model estimates, not guarantees of customer behaviour.")

elif page == "Dashboard & History":
    st.header("📈 Customer Churn Dashboard")
    history_df = load_prediction_history()

    if history_df.empty:
        st.info("No predictions saved yet. Make a prediction first to populate this dashboard.")
    else:
        total = len(history_df)
        leaving = int((history_df["Prediction"] == "Likely to Leave").sum())
        staying = int((history_df["Prediction"] == "Likely to Stay").sum())
        churn_share = leaving / total * 100 if total else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Predictions", total)
        c2.metric("Likely to Leave", leaving)
        c3.metric("Likely to Stay", staying)
        c4.metric("Predicted Churn Share", f"{churn_share:.1f}%")

        st.divider()
        left, right = st.columns(2)
        with left:
            st.subheader("Prediction Distribution")
            distribution = history_df["Prediction"].value_counts().reindex(
                ["Likely to Leave", "Likely to Stay"], fill_value=0
            )
            st.bar_chart(distribution)
        with right:
            st.subheader("Average Churn Probability by Contract")
            averages = history_df.groupby("Contract")["Churn Probability (%)"].mean().dropna()
            if averages.empty:
                st.caption("Probability data is not available for these records.")
            else:
                st.bar_chart(averages)

        st.divider()
        st.subheader("Prediction History")
        search = st.text_input("Search history by contract or prediction")
        filtered_df = history_df.copy()
        if search.strip():
            mask = (
                filtered_df["Contract"].astype(str).str.contains(search, case=False, na=False)
                | filtered_df["Prediction"].astype(str).str.contains(search, case=False, na=False)
            )
            filtered_df = filtered_df[mask]
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Prediction History (CSV)",
            data=csv,
            file_name="customer_churn_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History", type="secondary"):
            clear_prediction_history()
            st.session_state.pop("latest_result", None)
            st.success("Prediction history cleared.")
            st.rerun()

st.divider()
st.caption("Customer Churn Prediction System | Streamlit + Logistic Regression")
