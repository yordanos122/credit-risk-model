import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -------------------------------
# 1. Load data
# -------------------------------
df = pd.read_csv("data/raw/data.csv")

# Ensure correct types
df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
df['Amount'] = df['Amount'].astype(float)

# -------------------------------
# 2. Calculate RFM metrics
# -------------------------------
SNAPSHOT_DATE = df['TransactionStartTime'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerId').agg({
    'TransactionStartTime': lambda x: (SNAPSHOT_DATE - x.max()).days,  # Recency
    'CustomerId': 'count',                                            # Frequency
    'Amount': 'sum'                                                   # Monetary
}).rename(columns={
    'TransactionStartTime': 'Recency',
    'CustomerId': 'Frequency',
    'Amount': 'Monetary'
}).reset_index()

print("RFM Sample:")
print(rfm.head())

# -------------------------------
# 3. Scale RFM features
# -------------------------------
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(
    rfm[['Recency', 'Frequency', 'Monetary']]
)

# -------------------------------
# 4. K-Means clustering
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
rfm['cluster'] = kmeans.fit_predict(rfm_scaled)

# -------------------------------
# 5. Identify High-Risk Cluster
# -------------------------------
cluster_summary = rfm.groupby('cluster')[['Recency', 'Frequency', 'Monetary']].mean()
print("\nCluster Summary:")
print(cluster_summary)

# High risk = highest Recency + lowest Frequency & Monetary
high_risk_cluster = cluster_summary['Recency'].idxmax()

rfm['is_high_risk'] = (rfm['cluster'] == high_risk_cluster).astype(int)

print("\nHigh-risk cluster:", high_risk_cluster)

# -------------------------------
# 6. Merge target back to main data
# -------------------------------
df_final = df.merge(
    rfm[['CustomerId', 'is_high_risk']],
    on='CustomerId',
    how='left'
)

df_final['is_high_risk'] = df_final['is_high_risk'].fillna(0).astype(int)

# -------------------------------
# 7. Save output
# -------------------------------
df_final.to_csv(
    "data/processed/data_with_high_risk_target.csv",
    index=False
)

print("\n✅ Task 4 completed successfully!")
print("Saved to: data/processed/data_with_high_risk_target.csv")
