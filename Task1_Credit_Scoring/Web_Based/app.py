"""
Credit Score Classification — Streamlit App
Built from the EDA & Modeling notebook for the CodeAlpha certification project.

Run with:  streamlit run app.py
"""

import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

st.set_page_config(
    page_title="Credit Score Classification",
    page_icon="💳",
    layout="wide",
)

PALETTE = {"Good": "#2ecc71", "Standard": "#f1c40f", "Poor": "#e74c3c"}
ORDER = ["Good", "Standard", "Poor"]

# ----------------------------------------------------------------------------
# 1. DATA LOADING + CLEANING  (identical logic to the notebook, cached)
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_raw(path="train.csv"):
    return pd.read_csv(path, low_memory=False)


def clean_numeric(series):
    s = series.astype(str).str.replace("_", "", regex=False).str.strip()
    s = s.replace({"": np.nan, "nan": np.nan, "NA": np.nan, "!@9#%8": np.nan})
    return pd.to_numeric(s, errors="coerce")


def parse_history(x):
    if pd.isna(x):
        return np.nan
    m = re.match(r"(\d+)\s*Years?\s*and\s*(\d+)\s*Months?", str(x))
    if m:
        return int(m.group(1)) * 12 + int(m.group(2))
    return np.nan


@st.cache_data(show_spinner=True)
def clean_data(df_raw):
    df = df_raw.copy()

    num_cols_to_fix = [
        "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
        "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly",
        "Monthly_Balance",
    ]
    for c in num_cols_to_fix:
        df[c] = clean_numeric(df[c])

    df["Occupation"] = df["Occupation"].replace("_______", np.nan)
    df["Credit_Mix"] = df["Credit_Mix"].replace("_", np.nan)
    df["Payment_Behaviour"] = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
    df["SSN"] = df["SSN"].where(df["SSN"].astype(str).str.match(r"^\d{3}-\d{2}-\d{4}$"), np.nan)

    df["Credit_History_Age_Months"] = df["Credit_History_Age"].apply(parse_history)

    df.loc[(df["Age"] < 14) | (df["Age"] > 100), "Age"] = np.nan
    df.loc[(df["Num_Bank_Accounts"] < 0) | (df["Num_Bank_Accounts"] > 15), "Num_Bank_Accounts"] = np.nan
    df.loc[(df["Num_Credit_Card"] < 0) | (df["Num_Credit_Card"] > 15), "Num_Credit_Card"] = np.nan
    df.loc[(df["Interest_Rate"] < 0) | (df["Interest_Rate"] > 40), "Interest_Rate"] = np.nan
    df.loc[(df["Num_of_Loan"] < 0) | (df["Num_of_Loan"] > 15), "Num_of_Loan"] = np.nan
    df.loc[(df["Num_of_Delayed_Payment"] < 0) | (df["Num_of_Delayed_Payment"] > 30), "Num_of_Delayed_Payment"] = np.nan
    df.loc[df["Amount_invested_monthly"] > 10000, "Amount_invested_monthly"] = np.nan
    df.loc[df["Monthly_Balance"] < 0, "Monthly_Balance"] = np.nan
    df.loc[df["Num_Credit_Inquiries"] > 50, "Num_Credit_Inquiries"] = np.nan

    static_like = [
        "Name", "Age", "SSN", "Occupation", "Annual_Income", "Num_Bank_Accounts",
        "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Credit_Mix",
        "Payment_of_Min_Amount", "Total_EMI_per_month",
    ]
    for c in static_like:
        mode_map = df.groupby("Customer_ID")[c].transform(
            lambda x: x.mode().iat[0] if not x.mode().empty else np.nan
        )
        df[c] = df[c].fillna(mode_map)

    monthly_varying = [
        "Monthly_Inhand_Salary", "Num_of_Delayed_Payment", "Changed_Credit_Limit",
        "Num_Credit_Inquiries", "Outstanding_Debt", "Amount_invested_monthly",
        "Monthly_Balance", "Credit_History_Age_Months", "Payment_Behaviour",
    ]
    for c in monthly_varying:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df.groupby("Customer_ID")[c].transform("median"))
        else:
            mode_map = df.groupby("Customer_ID")[c].transform(
                lambda x: x.mode().iat[0] if not x.mode().empty else np.nan
            )
            df[c] = df[c].fillna(mode_map)

    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
        else:
            if df[c].isna().any():
                df[c] = df[c].fillna(df[c].mode().iat[0])

    df["Type_of_Loan"] = df["Type_of_Loan"].fillna("No Loan")
    df["Num_Loan_Types"] = df["Type_of_Loan"].apply(
        lambda x: 0 if x == "No Loan" else len(str(x).split(","))
    )
    return df


# ----------------------------------------------------------------------------
# 2. MODEL TRAINING (cached as a resource so it only runs once)
# ----------------------------------------------------------------------------

FEATURE_DROP_COLS = ["ID", "Customer_ID", "Name", "SSN", "Month", "Credit_History_Age", "Type_of_Loan"]
TARGET_COL = "Credit_Score"


@st.cache_resource(show_spinner=True)
def train_models(df):
    X = df.drop(columns=FEATURE_DROP_COLS + [TARGET_COL]).copy()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c].astype(str))
        encoders[c] = le

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    acc_lr = accuracy_score(y_test, lr.predict(X_test))

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=20, min_samples_split=4, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, pred_rf)

    report = classification_report(
        y_test, pred_rf, target_names=target_encoder.classes_, output_dict=True
    )
    cm = confusion_matrix(y_test, pred_rf)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

    return {
        "model": rf,
        "encoders": encoders,
        "target_encoder": target_encoder,
        "feature_columns": X.columns.tolist(),
        "acc_lr": acc_lr,
        "acc_rf": acc_rf,
        "report": report,
        "cm": cm,
        "importances": importances,
    }


# ----------------------------------------------------------------------------
# 3. SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------

st.sidebar.title("💳 Credit Score App")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "🧹 Data Cleaning", "📊 EDA", "🤖 Model Performance", "🔮 Predict"],
)

st.sidebar.markdown("---")
st.sidebar.caption("Built for the CodeAlpha certification project — predicts customer Credit Score (Good / Standard / Poor).")

with st.spinner("Loading data..."):
    raw_df = load_raw()
    clean_df = clean_data(raw_df)

bundle = train_models(clean_df)

# ----------------------------------------------------------------------------
# 4. PAGE: OVERVIEW
# ----------------------------------------------------------------------------

if page == "🏠 Overview":
    st.title("💳 Credit Score Classification")
    st.markdown(
        """
        This app explores a bank's customer dataset and predicts a customer's **Credit Score**
        (`Good`, `Standard`, or `Poor`) using a machine learning model trained on cleaned,
        real-world banking data.

        Use the sidebar to move through the project:
        - **Data Cleaning** — how heavily corrupted raw data was fixed
        - **EDA** — visual patterns behind credit risk
        - **Model Performance** — accuracy, confusion matrix, feature importance
        - **Predict** — enter a customer's details and get a live prediction
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw_df.shape[0]:,}")
    c2.metric("Columns", raw_df.shape[1])
    c3.metric("Unique Customers", f"{raw_df['Customer_ID'].nunique():,}")
    c4.metric("Random Forest Accuracy", f"{bundle['acc_rf']*100:.1f}%")

    st.subheader("Raw data sample")
    st.dataframe(raw_df.head(10), use_container_width=True)

    st.subheader("Target distribution")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.countplot(
        data=clean_df, x="Credit_Score", order=ORDER,
        palette=[PALETTE[k] for k in ORDER], ax=ax,
    )
    ax.set_title("Credit Score Distribution")
    st.pyplot(fig, use_container_width=False)

# ----------------------------------------------------------------------------
# 5. PAGE: DATA CLEANING
# ----------------------------------------------------------------------------

elif page == "🧹 Data Cleaning":
    st.title("🧹 Data Cleaning")
    st.markdown(
        """
        The raw dataset contains heavy corruption typical of real banking exports:
        stray underscores in numbers (`'28_'`), placeholder garbage tokens
        (`'_______'`, `'!@9#%8'`, `'__10000__'`), and impossible values
        (negative ages, `Num_Bank_Accounts = 1798`).

        Since each `Customer_ID` has 8 monthly rows, missing/corrupted values are
        recovered from that same customer's other rows — **mode** for attributes that
        should stay constant (age, occupation, income...) and **median** for
        attributes that legitimately vary month to month (balance, delayed payments...).
        """
    )

    null_before = raw_df.isnull().sum()
    null_before = null_before[null_before > 0].sort_values(ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Missing values — before cleaning")
        st.dataframe(null_before.rename("missing_count"), use_container_width=True)
    with col2:
        st.subheader("Missing values — after cleaning")
        st.success(f"Total missing values remaining: **{clean_df.isnull().sum().sum()}**")
        st.dataframe(clean_df.describe().T.round(2), use_container_width=True, height=420)

    st.subheader("Garbage values found in raw columns (examples)")
    st.code(
        "Age: '28_', '-500'\n"
        "Annual_Income: '34847.84_'\n"
        "Occupation: '_______'\n"
        "Credit_Mix: '_'\n"
        "Payment_Behaviour: '!@9#%8'\n"
        "Amount_invested_monthly: '__10000__'\n"
        "Num_Bank_Accounts: 1798 (impossible)\n"
        "Credit_History_Age: '22 Years and 1 Months'  -> parsed to 265 months",
        language="text",
    )

    st.subheader("Cleaned data sample")
    st.dataframe(clean_df.head(10), use_container_width=True)

# ----------------------------------------------------------------------------
# 6. PAGE: EDA
# ----------------------------------------------------------------------------

elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Demographics", "Financial Behavior", "Categorical Factors", "Correlations"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(
                data=clean_df, x="Age", hue="Credit_Score", hue_order=ORDER, bins=30,
                multiple="stack", palette=[PALETTE[k] for k in ORDER], ax=ax,
            )
            ax.set_title("Age Distribution by Credit Score")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=clean_df, x="Credit_Score", y="Annual_Income", order=ORDER,
                showfliers=False, palette=[PALETTE[k] for k in ORDER], ax=ax,
            )
            ax.set_title("Annual Income by Credit Score")
            st.pyplot(fig)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=clean_df, x="Credit_Score", y="Outstanding_Debt", order=ORDER,
                showfliers=False, palette=[PALETTE[k] for k in ORDER], ax=ax,
            )
            ax.set_title("Outstanding Debt by Credit Score")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=clean_df, x="Credit_Score", y="Num_of_Delayed_Payment", order=ORDER,
                showfliers=False, palette=[PALETTE[k] for k in ORDER], ax=ax,
            )
            ax.set_title("Delayed Payments by Credit Score")
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        sns.boxplot(
            data=clean_df, x="Credit_Score", y="Credit_Utilization_Ratio", order=ORDER,
            showfliers=False, palette=[PALETTE[k] for k in ORDER], ax=ax,
        )
        ax.set_title("Credit Utilization Ratio by Credit Score")
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.countplot(
            data=clean_df, x="Credit_Mix", hue="Credit_Score", hue_order=ORDER,
            order=["Good", "Standard", "Bad"], palette=[PALETTE[k] for k in ORDER], ax=ax,
        )
        ax.set_title("Credit Mix vs Credit Score")
        st.pyplot(fig)

        top_occ = clean_df["Occupation"].value_counts().head(10).index
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.countplot(
            data=clean_df[clean_df["Occupation"].isin(top_occ)], y="Occupation",
            hue="Credit_Score", hue_order=ORDER, order=top_occ,
            palette=[PALETTE[k] for k in ORDER], ax=ax,
        )
        ax.set_title("Top 10 Occupations vs Credit Score")
        st.pyplot(fig)

    with tab4:
        numeric_cols = [
            "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
            "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
            "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
            "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age_Months",
            "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
        ]
        fig, ax = plt.subplots(figsize=(13, 10))
        sns.heatmap(
            clean_df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax,
        )
        ax.set_title("Correlation Heatmap of Numeric Features")
        st.pyplot(fig)

# ----------------------------------------------------------------------------
# 7. PAGE: MODEL PERFORMANCE
# ----------------------------------------------------------------------------

elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    c1, c2 = st.columns(2)
    c1.metric("Logistic Regression Accuracy", f"{bundle['acc_lr']*100:.2f}%")
    c2.metric("Random Forest Accuracy", f"{bundle['acc_rf']*100:.2f}%")

    st.subheader("Classification Report — Random Forest (best model)")
    report_df = pd.DataFrame(bundle["report"]).T.round(3)
    st.dataframe(report_df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(
            bundle["cm"], annot=True, fmt="d", cmap="Blues",
            xticklabels=bundle["target_encoder"].classes_,
            yticklabels=bundle["target_encoder"].classes_, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.subheader("Top Feature Importances")
        top_imp = bundle["importances"].head(12)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=top_imp.values, y=top_imp.index, palette="viridis", ax=ax)
        ax.set_xlabel("Importance")
        st.pyplot(fig)

    st.info(
        "Random Forest was selected as the final model: it gives the best balance of "
        "accuracy and stability, with consistent precision/recall across all three classes."
    )

# ----------------------------------------------------------------------------
# 8. PAGE: PREDICT
# ----------------------------------------------------------------------------

elif page == "🔮 Predict":
    st.title("🔮 Predict a Customer's Credit Score")
    st.markdown("Fill in the customer's details below and click **Predict** to classify their credit score.")

    encoders = bundle["encoders"]

    def options_for(col):
        return sorted(encoders[col].classes_.tolist())

    with st.form("predict_form"):
        st.subheader("Personal & Income")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=14, max_value=100, value=30)
        occupation = c2.selectbox("Occupation", options_for("Occupation"))
        annual_income = c3.number_input("Annual Income ($)", min_value=0.0, value=50000.0, step=1000.0)

        c1, c2, c3 = st.columns(3)
        monthly_salary = c1.number_input("Monthly In-hand Salary ($)", min_value=0.0, value=4000.0, step=100.0)
        num_bank_accounts = c2.number_input("Number of Bank Accounts", min_value=0, max_value=15, value=3)
        num_credit_card = c3.number_input("Number of Credit Cards", min_value=0, max_value=15, value=4)

        st.subheader("Loans & Interest")
        c1, c2, c3 = st.columns(3)
        interest_rate = c1.number_input("Interest Rate (%)", min_value=0, max_value=40, value=10)
        num_of_loan = c2.number_input("Number of Loans", min_value=0, max_value=15, value=2)
        num_loan_types = c3.number_input("Number of Loan Types", min_value=0, max_value=10, value=2)

        st.subheader("Payment Behavior")
        c1, c2, c3 = st.columns(3)
        delay_from_due_date = c1.number_input("Avg. Delay From Due Date (days)", min_value=0, max_value=100, value=10)
        num_delayed_payment = c2.number_input("Number of Delayed Payments", min_value=0, max_value=30, value=5)
        payment_of_min_amount = c3.selectbox("Pays Minimum Amount?", options_for("Payment_of_Min_Amount"))

        c1, c2 = st.columns(2)
        payment_behaviour = c1.selectbox("Payment Behaviour", options_for("Payment_Behaviour"))
        credit_mix = c2.selectbox("Credit Mix", options_for("Credit_Mix"))

        st.subheader("Credit Profile")
        c1, c2, c3 = st.columns(3)
        changed_credit_limit = c1.number_input("Changed Credit Limit", value=5.0, step=0.5)
        num_credit_inquiries = c2.number_input("Number of Credit Inquiries", min_value=0.0, max_value=50.0, value=4.0)
        outstanding_debt = c3.number_input("Outstanding Debt ($)", min_value=0.0, value=1000.0, step=50.0)

        c1, c2, c3 = st.columns(3)
        credit_utilization = c1.number_input("Credit Utilization Ratio (%)", min_value=0.0, max_value=100.0, value=30.0)
        credit_history_months = c2.number_input("Credit History (months)", min_value=0, max_value=600, value=180)
        total_emi = c3.number_input("Total EMI per Month ($)", min_value=0.0, value=100.0, step=10.0)

        c1, c2 = st.columns(2)
        amount_invested = c1.number_input("Amount Invested Monthly ($)", min_value=0.0, max_value=10000.0, value=100.0)
        monthly_balance = c2.number_input("Monthly Balance ($)", min_value=0.0, value=400.0, step=10.0)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        input_dict = {
            "Age": age,
            "Occupation": occupation,
            "Annual_Income": annual_income,
            "Monthly_Inhand_Salary": monthly_salary,
            "Num_Bank_Accounts": num_bank_accounts,
            "Num_Credit_Card": num_credit_card,
            "Interest_Rate": interest_rate,
            "Num_of_Loan": num_of_loan,
            "Delay_from_due_date": delay_from_due_date,
            "Num_of_Delayed_Payment": num_delayed_payment,
            "Changed_Credit_Limit": changed_credit_limit,
            "Num_Credit_Inquiries": num_credit_inquiries,
            "Credit_Mix": credit_mix,
            "Outstanding_Debt": outstanding_debt,
            "Credit_Utilization_Ratio": credit_utilization,
            "Payment_of_Min_Amount": payment_of_min_amount,
            "Total_EMI_per_month": total_emi,
            "Amount_invested_monthly": amount_invested,
            "Payment_Behaviour": payment_behaviour,
            "Monthly_Balance": monthly_balance,
            "Credit_History_Age_Months": credit_history_months,
            "Num_Loan_Types": num_loan_types,
        }

        row = pd.DataFrame([input_dict])
        for c, le in encoders.items():
            row[c] = le.transform(row[c].astype(str))

        row = row[bundle["feature_columns"]]

        pred = bundle["model"].predict(row)[0]
        proba = bundle["model"].predict_proba(row)[0]
        pred_label = bundle["target_encoder"].inverse_transform([pred])[0]

        st.markdown("---")
        color = PALETTE.get(pred_label, "#3498db")
        st.markdown(
            f"<h2 style='text-align:center;color:{color};'>Predicted Credit Score: {pred_label}</h2>",
            unsafe_allow_html=True,
        )

        proba_df = pd.Series(proba, index=bundle["target_encoder"].classes_).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.barplot(
            x=proba_df.values, y=proba_df.index,
            palette=[PALETTE.get(k, "#3498db") for k in proba_df.index], ax=ax,
        )
        ax.set_xlabel("Predicted Probability")
        ax.set_xlim(0, 1)
        st.pyplot(fig)
