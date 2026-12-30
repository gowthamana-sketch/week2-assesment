
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load dataset
df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded:", df.shape)

# 2. Select numeric columns
columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount"
]

X = df[columns].copy()

# 3. Handle missing values
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# 4. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# 5. Run K-Means for k = 2 to 8
inertia_values = []
silhouette_values = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia_values.append(kmeans.inertia_)

    score = silhouette_score(X_scaled, labels)
    silhouette_values.append(score)

    print(
        f"k = {k}, "
        f"Inertia = {kmeans.inertia_:.2f}, "
        f"Silhouette Score = {score:.4f}"
    )

# 6. Plot elbow curve
plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), inertia_values, marker="o")
plt.title("K-Means Elbow Curve")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)

plt.savefig("reports/task3_elbow_curve.png")
plt.show()

# 7. Plot silhouette scores
plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), silhouette_values, marker="o")
plt.title("K-Means Silhouette Scores")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)

plt.savefig("reports/task3_silhouette_scores.png")
plt.show()

# 8. Select best k using silhouette score
best_k = range(2, 9)[np.argmax(silhouette_values)]

print("\nBest k based on silhouette score:", best_k)

# 9. Train final K-Means model
final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Customer_Segment"] = final_kmeans.fit_predict(X_scaled)

# 10. Describe customer segments
segment_summary = df.groupby("Customer_Segment")[columns].mean().round(2)

print("\n===== CUSTOMER SEGMENT SUMMARY =====")
print(segment_summary)

# 11. Save results
df.to_csv("reports/task3_clustered_loans.csv", index=False)

segment_summary.to_csv(
    "reports/task3_segment_summary.csv"
)

print("\nPART 3 COMPLETED SUCCESSFULLY!")
