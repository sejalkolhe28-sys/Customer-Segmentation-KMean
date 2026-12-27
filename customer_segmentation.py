%%writefile customer_segmentation.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Generate customer dataset
centers = [
    [25, 75], [25, 25], [55, 50],
    [85, 80], [85, 20]
]

X, _ = make_blobs(
    n_samples=200,
    centers=centers,
    cluster_std=7,
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=["Annual Income (k$)", "Spending Score (1-100)"]
)

df["Annual Income (k$)"] = df["Annual Income (k$)"].clip(15, 137)
df["Spending Score (1-100)"] = df["Spending Score (1-100)"].clip(1, 100)

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Train K-Means model
model = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

# Display results
print("Customer Segmentation Completed!")
print(df.head())
print("\nCluster Counts:")
print(df["Cluster"].value_counts().sort_index())

# Visualize clusters
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis"
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.show()
