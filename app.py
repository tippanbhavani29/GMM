import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="GMM Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODELS
# ==========================================

gmm = joblib.load("models/gmm.pkl")
scaler = joblib.load("models/scaler.pkl")

df = pd.read_csv(
    "models/clustered_customers.csv"
)

# ==========================================
# CLUSTER LABELS
# ==========================================

cluster_labels = {
    0: "Average Customers",
    1: "High Income - High Spending",
    2: "Budget Customers",
    3: "High Income - Low Spending",
    4: "Low Income - High Spending"
}

# ==========================================
# TITLE
# ==========================================

st.title("📊 Customer Segmentation using GMM")

st.markdown("""
### Gaussian Mixture Model (GMM)

Unlike K-Means, GMM performs:

✅ Soft Clustering

✅ Probability-Based Predictions

✅ Confidence Scoring

A customer can belong to multiple clusters
with different probabilities.
""")

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("Project Information")

st.sidebar.info("""
Algorithm:
Gaussian Mixture Model

Dataset:
Mall Customers Dataset

Features:
- Annual Income
- Spending Score
""")

# ==========================================
# USER INPUT
# ==========================================

st.subheader("Customer Prediction")

income = st.slider(
    "Annual Income (k$)",
    min_value=0,
    max_value=150,
    value=50
)

score = st.slider(
    "Spending Score (1-100)",
    min_value=1,
    max_value=100,
    value=50
)

# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict Segment"):

    user = np.array(
        [[income, score]]
    )

    user_scaled = scaler.transform(
        user
    )

    cluster = gmm.predict(
        user_scaled
    )[0]

    probabilities = gmm.predict_proba(
        user_scaled
    )[0]

    confidence = (
        np.max(probabilities) * 100
    )

    st.success(
        f"Predicted Segment: {cluster_labels.get(cluster)}"
    )

    st.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )

    # Probability Table

    st.subheader(
        "Cluster Probabilities"
    )

    prob_df = pd.DataFrame({
        "Cluster":
        [f"Cluster {i}"
         for i in range(len(probabilities))],

        "Probability":
        probabilities
    })

    st.dataframe(
        prob_df,
        use_container_width=True
    )

    fig = px.bar(
        prob_df,
        x="Cluster",
        y="Probability",
        title="Cluster Membership Probability"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==========================================
# CLUSTER DISTRIBUTION
# ==========================================

st.markdown("---")

st.subheader(
    "Cluster Distribution"
)

cluster_counts = (
    df["Cluster"]
    .value_counts()
    .reset_index()
)

cluster_counts.columns = [
    "Cluster",
    "Count"
]

fig = px.bar(
    cluster_counts,
    x="Cluster",
    y="Count",
    title="Customers per Cluster"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# CLUSTER VISUALIZATION
# ==========================================

st.markdown("---")

st.subheader(
    "Customer Segmentation"
)

fig = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color="Cluster",
    hover_data=[
        "Age",
        "Gender"
    ]
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==========================================
# CLUSTER SUMMARY
# ==========================================

st.markdown("---")

st.subheader(
    "Cluster Summary"
)

summary = (
    df.groupby("Cluster")
    .mean(numeric_only=True)
)

st.dataframe(
    summary,
    use_container_width=True
)

# ==========================================
# SAMPLE CUSTOMERS
# ==========================================

st.markdown("---")

st.subheader(
    "Sample Customers"
)

for cluster_id in sorted(
    df["Cluster"].unique()
):

    with st.expander(
        f"Cluster {cluster_id}"
    ):

        st.write(
            cluster_labels.get(
                cluster_id,
                f"Cluster {cluster_id}"
            )
        )

        sample = df[
            df["Cluster"] == cluster_id
        ].head(10)

        st.dataframe(
            sample,
            use_container_width=True
        )

# ==========================================
# DATASET PREVIEW
# ==========================================

st.markdown("---")

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head(20),
    use_container_width=True
)