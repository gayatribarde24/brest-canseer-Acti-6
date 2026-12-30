
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- PROFESSIONAL CSS DESIGN ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F3F6FB;
}

/* Main content */
.main .block-container {
    padding: 2rem 2.5rem;
}

/* Main headings */
h1 {
    color: #142D4E !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2 {
    color: #17365D !important;
    font-size: 27px !important;
    font-weight: 700 !important;
}

h3, h4 {
    color: #24476A !important;
    font-weight: 700 !important;
}

/* Paragraphs and normal text */
.stApp p,
.stApp li,
.stApp label,
.stMarkdown,
.stMarkdown p {
    color: #263445 !important;
    opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #142D4E;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #FFFFFF !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 20px !important;
    border: 1px solid #D9E2EF !important;
    border-radius: 14px !important;
    box-shadow: 0px 3px 10px rgba(20,45,78,0.08);
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #53657A !important;
    opacity: 1 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #17365D !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #2457A7 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}

.stButton button p,
.stFormSubmitButton button p {
    color: #FFFFFF !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

/* Input boxes */
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    border: 1px solid #B9C8DA !important;
}

/* Select and radio labels */
.stSelectbox label,
.stRadio label {
    color: #263445 !important;
}

/* Alerts */
.stAlert {
    border-radius: 10px;
}

/* Horizontal line */
hr {
    border-color: #D6DFEA !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #52657B;
    padding: 20px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():

    df = pd.read_csv("data.csv")

    df.columns = df.columns.str.strip()

    if "diagnosis" not in df.columns:
        raise ValueError("Diagnosis column not found in data.csv")

    df["diagnosis"] = (
        df["diagnosis"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["diagnosis"] = df["diagnosis"].map({
        "B": 0,
        "M": 1,
        "BENIGN": 0,
        "MALIGNANT": 1,
        "0": 0,
        "1": 1
    })

    df = df.dropna(subset=["diagnosis"])

    df = df.drop(
        columns=["id", "Unnamed: 32"],
        errors="ignore"
    )

    df = df.drop_duplicates()

    for column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna()

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.info("Check that data.csv is in the same folder as app.py.")
    st.stop()


# ---------------- DATA PREPROCESSING ----------------

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"].astype(int)

X = X.select_dtypes(include=np.number)

X = X.loc[:, X.nunique() > 1]

if X.empty or len(df) < 10 or y.nunique() != 2:
    st.error("Dataset does not contain enough valid data.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ---------------- MODEL TRAINING ----------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# ---------------- MODEL METRICS ----------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🎗️ BREAST CANCER AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "DASHBOARD MENU",
    [
        "Home",
        "Dataset Analysis",
        "Model Performance",
        "Cancer Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "**Project:** Breast Cancer Classification"
)

st.sidebar.markdown(
    "**Algorithm:** Logistic Regression"
)

st.sidebar.markdown(
    "**Dataset:** Wisconsin Diagnostic"
)


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("🎗️ Breast Cancer Prediction Dashboard")

    st.subheader(
        "Machine Learning Based Breast Cancer Classification"
    )

    st.write(
        "An interactive machine learning application that "
        "classifies breast cancer diagnostic records into "
        "Benign and Malignant categories."
    )

    st.markdown("---")

    # Dashboard metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        len(df)
    )

    col2.metric(
        "Input Features",
        X.shape[1]
    )

    col3.metric(
        "Training Records",
        len(X_train)
    )

    col4.metric(
        "Testing Records",
        len(X_test)
    )

    st.markdown("---")

    st.header("Project Information")

    st.write("**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset")

    st.write("**Algorithm:** Logistic Regression")

    st.write("**Preprocessing:** StandardScaler")

    st.write("**Train-Test Split:** 80:20")

    st.write("**Class 0:** Benign")

    st.write("**Class 1:** Malignant")

    st.markdown("---")

    st.header("Project Workflow")

    workflow = [
        "1. Dataset Collection",
        "2. Data Cleaning",
        "3. Feature Selection",
        "4. Feature Scaling",
        "5. Model Training",
        "6. Model Evaluation",
        "7. Breast Cancer Prediction"
    ]

    for step in workflow:
        st.write(step)

    st.success("Logistic Regression model trained successfully!")


# ---------------- DATASET ANALYSIS ----------------

elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.write(
        "Explore the dataset, numerical features and "
        "distribution of Benign and Malignant cases."
    )

    st.header("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.header("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])

    col2.metric("Total Columns", df.shape[1])

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.header("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.header("Diagnosis Distribution")

    counts = y.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        x=["Benign", "Malignant"],
        y=[
            counts.get(0, 0),
            counts.get(1, 0)
        ],
        ax=ax
    )

    ax.set_title("Benign vs Malignant Cases")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Number of Records")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.header("Feature Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(13, 9))

    sns.heatmap(
        X.corr(),
        cmap="coolwarm",
        ax=ax,
        linewidths=0.1
    )

    ax.set_title("Correlation Between Features")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "Evaluation of Logistic Regression using "
        "the testing dataset."
    )

    st.header("Performance Metrics")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

    col5.metric(
        "ROC-AUC",
        f"{roc_auc:.3f}"
    )

    st.markdown("---")

    st.header("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"],
        ax=ax,
        annot_kws={"size": 16}
    )

    ax.set_xlabel("Predicted Diagnosis")
    ax.set_ylabel("Actual Diagnosis")
    ax.set_title("Confusion Matrix")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.header("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malignant"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    st.header("ROC Curve")

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.3f}",
        linewidth=2
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic Curve")
    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ---------------- CANCER PREDICTION ----------------

elif page == "Cancer Prediction":

    st.title("🔍 Breast Cancer Prediction")

    st.write(
        "Enter diagnostic feature values to obtain "
        "a prediction using the trained Logistic Regression model."
    )

    st.warning(
        "Educational demonstration only. This result is not "
        "a medical diagnosis. Consult a qualified healthcare "
        "professional for medical decisions."
    )

    st.markdown("---")

    st.header("Enter Diagnostic Features")

    with st.form("prediction_form"):

        values = {}

        feature_list = list(X.columns)

        columns = st.columns(3)

        for i, feature in enumerate(feature_list):

            default_value = float(X[feature].median())

            with columns[i % 3]:

                values[feature] = st.number_input(
                    feature,
                    value=default_value,
                    format="%.6f"
                )

        submitted = st.form_submit_button(
            "Predict Breast Cancer",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [values],
            columns=feature_list
        )

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        st.markdown("---")

        st.header("Prediction Result")

        if prediction == 0:

            st.success("Prediction: BENIGN")

        else:

            st.error("Prediction: MALIGNANT")

        col1, col2 = st.columns(2)

        col1.metric(
            "Benign Probability",
            f"{probabilities[0] * 100:.2f}%"
        )

        col2.metric(
            "Malignant Probability",
            f"{probabilities[1] * 100:.2f}%"
        )

        st.progress(float(probabilities[1]))

        st.caption(
            "Probabilities are model estimates, not confirmed "
            "clinical findings."
        )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Breast Cancer Classification Dashboard<br>
        Machine Learning Project | Logistic Regression
    </div>
    """,
    unsafe_allow_html=True
)
