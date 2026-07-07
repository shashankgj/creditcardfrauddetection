import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

# Set Streamlit page configuration
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection App")

# Sidebar
st.sidebar.header("📁 Upload & Options")
uploaded_file = st.sidebar.file_uploader("Upload your creditcard.csv file", type=["csv"])

# Cache data loading
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    return df

# Cache model training
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

if uploaded_file:
    data = load_data(uploaded_file)

    # Sidebar toggles
    show_data = st.sidebar.checkbox("Show Dataset Preview")
    show_info = st.sidebar.checkbox("Show Data Info")
    show_class_plot = st.sidebar.checkbox("Show Class Distribution Plot")
    show_fraud_hist = st.sidebar.checkbox("Show Fraud Amount Histogram")
    show_report = st.sidebar.checkbox("Show Classification Report")
    show_confusion = st.sidebar.checkbox("Show Confusion Matrix")
    show_metrics = st.sidebar.checkbox("Show Key Metrics")
    show_importance = st.sidebar.checkbox("Show Feature Importances")

    if show_data:
        st.subheader("📄 Dataset Preview")
        st.write(data.sample(5))

    if show_info:
        st.subheader("📊 Dataset Info")
        st.write(f"Shape: {data.shape}")
        st.write("Missing values per column:")
        st.write(data.isnull().sum())

    # Fraud metrics
    frauds = data['Class'].value_counts()
    fraud_pct = (frauds[1] / frauds.sum()) * 100
    avg_fraud_amt = data[data['Class'] == 1]['Amount'].mean()

    st.success(f"🚨 Fraud Percentage: {fraud_pct:.2f}%")
    st.success(f"💸 Average Fraud Amount: ${avg_fraud_amt:.2f}")

    if show_class_plot:
        st.subheader("📈 Class Distribution (Log Scale)")
        fig1, ax1 = plt.subplots()
        sns.barplot(x=frauds.index, y=frauds.values, palette=["skyblue", "salmon"], ax=ax1)
        ax1.set_xticklabels(["Non-Fraud", "Fraud"])
        ax1.set_yscale("log")
        for i, val in enumerate(frauds.values):
            ax1.text(i, val + 10, f"{val:,}", ha="center", fontweight="bold")
        ax1.set_title("Transaction Classes")
        st.pyplot(fig1)

    if show_fraud_hist:
        st.subheader("💰 Fraud Transaction Amount Histogram")
        fig2, ax2 = plt.subplots()
        filtered = data[data['Class'] == 1]['Amount']
        filtered = filtered[filtered < 1000]  # Clip to improve readability
        ax2.hist(filtered, bins=5, color="tomato", edgecolor="black")
        ax2.set_title("Fraud Transaction Amounts (< $1000)")
        ax2.set_xlabel("Amount")
        ax2.set_ylabel("Frequency")
        st.pyplot(fig2)

    # Prepare ML
    X = data.drop("Class", axis=1)
    y = data["Class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)

    if show_report:
        st.subheader("📋 Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.write(pd.DataFrame(report).transpose())

    if show_confusion:
        st.subheader("🔷 Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig3, ax3 = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Non-Fraud", "Fraud"],
                    yticklabels=["Non-Fraud", "Fraud"], ax=ax3)
        ax3.set_xlabel("Predicted")
        ax3.set_ylabel("Actual")
        st.pyplot(fig3)

    if show_metrics:
        st.subheader("📈 Key Metrics")
        st.write(f"**Precision**: {precision_score(y_test, y_pred):.4f}")
        st.write(f"**Recall**: {recall_score(y_test, y_pred):.4f}")
        st.write(f"**F1 Score**: {f1_score(y_test, y_pred):.4f}")

    if show_importance:
        st.subheader("🏆 Top 10 Feature Importances")
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = X.columns
        fig4, ax4 = plt.subplots(figsize=(10, 5))
        sns.barplot(x=importances[indices][:10], y=features[indices][:10], palette="viridis", ax=ax4)
        ax4.set_title("Top 10 Important Features")
        st.pyplot(fig4)

else:
    st.info("📤 Upload your `creditcard.csv` file to get started.")