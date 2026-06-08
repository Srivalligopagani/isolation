import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="Isolation Forest Dashboard",
    page_icon="🚨",
    layout="wide"
)

# ------------------------------------------------
# CUSTOM CSS
# ------------------------------------------------

st.markdown("""
<style>

.hero{
    padding:25px;
    border-radius:15px;
    background:linear-gradient(135deg,#dc2626,#f97316);
    color:white;
    text-align:center;
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# HERO
# ------------------------------------------------

st.markdown("""
<div class='hero'>
<h1>🚨 Isolation Forest Dashboard</h1>
<p>Anomaly Detection using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------
# DATASET
# ------------------------------------------------

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

st.sidebar.header("⚙️ Settings")

contamination = st.sidebar.slider(
    "Contamination Rate",
    0.01,
    0.20,
    0.05
)

# ------------------------------------------------
# PREPROCESSING
# ------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df)

# ------------------------------------------------
# MODEL
# ------------------------------------------------

model = IsolationForest(
    contamination=contamination,
    random_state=42
)

predictions = model.fit_predict(X_scaled)

df["Anomaly"] = predictions

# ------------------------------------------------
# METRICS
# ------------------------------------------------

normal_count = sum(predictions == 1)
anomaly_count = sum(predictions == -1)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Samples", len(df))

with c2:
    st.metric("Normal Records", normal_count)

with c3:
    st.metric("Anomalies", anomaly_count)

# ------------------------------------------------
# DATASET PREVIEW
# ------------------------------------------------

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# ------------------------------------------------
# ANOMALY DISTRIBUTION
# ------------------------------------------------

st.subheader("📊 Anomaly Distribution")

counts = pd.Series(predictions).value_counts()

fig1, ax1 = plt.subplots(figsize=(6,4))

ax1.bar(
    ["Normal", "Anomaly"],
    [normal_count, anomaly_count]
)

ax1.set_ylabel("Count")
ax1.set_title("Isolation Forest Results")

st.pyplot(fig1)

# ------------------------------------------------
# VISUALIZATION
# ------------------------------------------------

st.subheader("🎯 Anomaly Visualization")

feature1 = st.selectbox(
    "X Axis",
    data.feature_names,
    index=0
)

feature2 = st.selectbox(
    "Y Axis",
    data.feature_names,
    index=1
)

fig2, ax2 = plt.subplots(figsize=(8,5))

scatter = ax2.scatter(
    df[feature1],
    df[feature2],
    c=predictions
)

ax2.set_xlabel(feature1)
ax2.set_ylabel(feature2)
ax2.set_title("Detected Anomalies")

st.pyplot(fig2)

# ------------------------------------------------
# ANOMALY RECORDS
# ------------------------------------------------

st.subheader("🚨 Detected Anomalies")

anomaly_df = df[df["Anomaly"] == -1]

st.dataframe(
    anomaly_df,
    use_container_width=True
)

# ------------------------------------------------
# DOWNLOAD
# ------------------------------------------------

csv = df.to_csv(index=False)

st.download_button(
    "⬇ Download Results",
    csv,
    "isolation_forest_results.csv",
    "text/csv"
)

