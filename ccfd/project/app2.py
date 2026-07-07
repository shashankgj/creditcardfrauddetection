import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection Dashboard")

# Sidebar
st.sidebar.header("📁 Upload & Options")

uploaded_file = st.sidebar.file_uploader("Upload your creditcard.csv file", type=["csv"])

show_data = st.sidebar.checkbox("Show Dataset Preview")
show_info = st.sidebar.checkbox("Show Data Info")
show_class_plot = st.sidebar.checkbox("Show Class Distribution Plot")
show_fraud_hist = st.sidebar.checkbox("Show Fraud Amount Histogram")
show_report = st.sidebar.checkbox("Show Classification Report")
show_confusion = st.sidebar.checkbox("Show Confusion Matrix")
show_metrics = st.sidebar.checkbox("Show Key Metrics")
show_importance = st.sidebar.checkbox("Show Feature Importances")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    if show_data:
        st.subheader("📄 Dataset Preview")
        st.write(data.tail())

    if show_info:
        st.subheader("📊 Data Info")
        st.write(f"Shape: {data.shape}")
        st.write("Null values per column:")
        st.write(data.isnull().sum())

    # Clean
    data.dropna(inplace=True)
    data.drop_duplicates(inplace=True)

    frauds = data['Class'].value_counts()
    fraud_percentage = (frauds[1] / frauds.sum()) * 100
    avg_fraud_amount = data[data['Class'] == 1]['Amount'].mean()

    st.success(f"🚨 Fraud transaction percentage: {fraud_percentage:.2f}%")
    st.success(f"💸 Avg Fraud Amount: ${avg_fraud_amount:.2f}")

    if show_class_plot:
     st.subheader("📊 Class Distribution (Log Scale)")

    fig1, ax1 = plt.subplots()

    # Barplot with color and log scale
    sns.barplot(x=frauds.index, y=frauds.values, ax=ax1, palette=["skyblue", "salmon"])

    # Set x-ticks
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(['Non-Fraud', 'Fraud'])

    # Set log scale to make small values more visible
    ax1.set_yscale("log")

    # Add value annotations above bars
    for i, val in enumerate(frauds.values):
        ax1.text(i, val + 10, f"{val:,}", ha='center', fontweight='bold', fontsize=10)

    ax1.set_title("Fraud vs Non-Fraud Transactions (Log Scale)")
    ax1.set_ylabel("Count (Log Scale)")
    ax1.set_xlabel("Transaction Class")

    st.pyplot(fig1)

    if show_fraud_hist:
        st.subheader("💰 Fraud Transaction Amount Distribution")
        fraud_amount = data[data['Class'] == 1]['Amount']
        fig2, ax2 = plt.subplots()
        ax2.hist(fraud_amount, bins=5)
        ax2.set_xlabel('Transaction Amount')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Fraud Transaction Amount Histogram')
        st.pyplot(fig2)

    # ML
    x = data.drop('Class', axis=1)
    y = data['Class']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=41)

    model = RandomForestClassifier(n_estimators=100, random_state=41)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    if show_report:
        st.subheader("📋 Classification Report")
        st.write(pd.DataFrame(report).transpose())

    if show_confusion:
        st.subheader("🔷 Confusion Matrix")
        fig3, ax3 = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Non-Fraud', 'Fraud'],
                    yticklabels=['Non-Fraud', 'Fraud'], ax=ax3)
        ax3.set_xlabel("Predicted")
        ax3.set_ylabel("Actual")
        ax3.set_title("Confusion Matrix")
        st.pyplot(fig3)

    if show_metrics:
        st.subheader("📈 Key Metrics")
        st.write(f"*Precision*: {precision_score(y_test, y_pred):.4f}")
        st.write(f"*Recall*: {recall_score(y_test, y_pred):.4f}")
        st.write(f"*F1 Score*: {f1_score(y_test, y_pred):.4f}")

    if show_importance:
        st.subheader("🏆 Top 10 Feature Importances")
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = x.columns

        fig4, ax4 = plt.subplots(figsize=(10, 5))
        sns.barplot(x=importances[indices][:10], y=features[indices][:10], ax=ax4)
        ax4.set_title("Top 10 Important Features")
        st.pyplot(fig4)

else:
    st.warning("Please upload a CSV file from the sidebar to begin.")