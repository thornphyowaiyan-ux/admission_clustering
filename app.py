import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import joblib 
import os
from sklearn.decomposition import PCA

org_df = pd.read_csv('../final project/admissions.csv')
feature_list = [
    'los_days',
    'num_procedures',
    'charlson_index',
    'hba1c',
    'creatinine',
    'haemoglobin',
    'systolic_bp'
]


X = org_df[feature_list].copy()
X_model = X

st.sidebar.title("Parameter Interface")
x_feature = st.sidebar.selectbox(
    "Select X-axis feature",
    feature_list,
    index=0,
    key="x_axis_feature",
)

y_feature = st.sidebar.selectbox(
    "Select Y-axis feature",
    feature_list,
    index=len(feature_list) - 1,
    key="y_axis_feature",
)

k = st.sidebar.slider(
    "Number of clusters (k)", 2, 10, 3
)

cluster_choice = st.sidebar.selectbox(
    "Select cluster to view", list(range(k))
)

# --------------------------------
# 3. Train K-Means Model
# --------------------------------

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X_model)

org_df["cluster"] = labels

model_file = "real_admid_cluster.pkl"




#---------------------------
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Standardize features first, then apply PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_model)

pca = PCA(n_components=2, random_state=42)
pca_scaled_2d = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    "PCA 1": pca_scaled_2d[:, 0],
    "PCA 2": pca_scaled_2d[:, 1],
    "cluster": labels,
})

# 1. Two Scatter Plots Side by Side
col_pca, col_feat = st.columns(2)

with col_pca:
  st.subheader("K-Means (k = 3): PCA 1 vs. PCA 2")
  fig, ax = plt.subplots()

  for c in sorted(pca_df["cluster"].unique()):
    c_data = pca_df[pca_df["cluster"] == c]
    sample_data = c_data.sample(min(len(c_data), 3000), random_state=42)
    ax.scatter(
        sample_data["PCA 1"],
        sample_data["PCA 2"],
        alpha=0.5,
        s=15,
        label=f"Cluster {c}",
    )

  ax.set_xlabel("PCA 1")
  ax.set_ylabel("PCA 2")
  ax.set_title("K-Means (k = 3): PCA 1 vs. PCA 2")
  ax.legend()
  st.pyplot(fig)

with col_feat:
  st.subheader("Cluster Scatter Plot")
  fig, ax = plt.subplots()

  for c in range(k):
    c_data = org_df[org_df["cluster"] == c]
    plot_data = c_data.sample(min(len(c_data), 3000), random_state=42)
    ax.scatter(
        plot_data[x_feature],
        plot_data[y_feature],
        alpha=0.6,
        label=f"Cluster {c}",
    )

  if X_model is X:
    xi = feature_list.index(x_feature)
    yi = feature_list.index(y_feature)
    centers_x = kmeans.cluster_centers_[:, xi]
    centers_y = kmeans.cluster_centers_[:, yi]
  else:
    centers_df = org_df.groupby("cluster")[[x_feature, y_feature]].mean()
    centers_x = centers_df[x_feature]
    centers_y = centers_df[y_feature]

  ax.scatter(
      centers_x,
      centers_y,
      marker="X",
      s=200,
      color="black",
      label="Cluster Centers",
  )

  ax.set_xlabel(x_feature)
  ax.set_ylabel(y_feature)
  ax.legend()
  st.pyplot(fig)

# 2. Model Evaluation Bar Chart Underneath

st.markdown("---")
st.subheader("Model Evaluation: Silhouette Score by k")

perf_df = pd.DataFrame({
    "k": ["k=2", "k=3", "k=4", "k=5", "k=6", "k=7"],
    "Silhouette Score": [0.473, 0.417, 0.369, 0.338, 0.309, 0.326],
}).set_index("k")

st.bar_chart(perf_df, height=300)



# --------------------------------
# 6. Predict Cluster for New Row
# --------------------------------
st.markdown("---")
st.header("Predict Cluster for New Record")

inputs = {}

with st.expander("1. Hospital Stay & Clinical History", expanded=True):
  col1, col2 = st.columns(2)
  with col1:
    inputs["los_days"] = st.slider(
        "los_days",
        min_value=float(X["los_days"].min()),
        max_value=float(X["los_days"].max()),
        value=float(X["los_days"].median()),
        step=1.0,
    )
    inputs["num_procedures"] = st.slider(
        "num_procedures",
        min_value=float(X["num_procedures"].min()),
        max_value=float(X["num_procedures"].max()),
        value=float(X["num_procedures"].median()),
        step=1.0,
    )
with col2:
    inputs["charlson_index"] = st.slider(
            "charlson_index",
            min_value=float(X["charlson_index"].min()),
            max_value=float(X["charlson_index"].max()),
            value=float(X["charlson_index"].median()),
            step=1.0,
        )
    
    inputs["systolic_bp"] = st.slider(
            "systolic_bp",
            min_value=float(X["systolic_bp"].min()),
            max_value=float(X["systolic_bp"].max()),
            value=float(X["systolic_bp"].median()),
            step=1.0,
        )

with st.expander("2. Lab Results"):
  col1, col2 = st.columns(2)
  with col1:
    inputs["hba1c"] = st.slider(
                "hba1c",
                min_value=float(X["hba1c"].min()),
                max_value=float(X["hba1c"].max()),
                value=float(X["hba1c"].median()),
                step=0.1,
            )
    inputs["creatinine"] = st.slider(
        "creatinine",
        min_value=float(X["creatinine"].min()),
        max_value=float(X["creatinine"].max()),
        value=float(X["creatinine"].median()),
        step=0.01,
    )
with col2:
    inputs["haemoglobin"] = st.slider(
        "haemoglobin",
        min_value=float(X["haemoglobin"].min()),
        max_value=float(X["haemoglobin"].max()),
        value=float(X["haemoglobin"].median()),
        step=0.1,
    )
    

if st.button("Predict Cluster"):
  # Ensure columns match exact model training order
  new_point_df = pd.DataFrame([inputs])[feature_list]

  new_point_model = new_point_df

  pred_cluster = int(kmeans.predict(new_point_model)[0])
  st.success(f"This record belongs to **Cluster {pred_cluster}**.")



with st.expander("Dataset"):
  st.write(f"The dataset contains {len(org_df)} records.")
  st.write("You can explore sample rows of the dataset below:")
  st.dataframe(org_df.head(30))