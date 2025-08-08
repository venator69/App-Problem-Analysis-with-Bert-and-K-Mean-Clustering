import pandas as pd
import matplotlib.pyplot as plt

# Baca hasil ringkasan per cluster
summary_df = pd.read_csv("cluster_summaries.csv")
reviews_df = pd.read_csv("clustered_reviews.csv")

# Hitung jumlah review per cluster
review_counts = reviews_df.groupby("cluster")["content"].count().reset_index()
review_counts.columns = ["cluster", "count"]

# Gabungkan dengan ringkasan
summary_df = summary_df.merge(review_counts, on="cluster")

# Plot horizontal bar chart
plt.figure(figsize=(10, 6))
plt.barh(summary_df["cluster"], summary_df["count"], color="skyblue")
plt.xlabel("Jumlah Review")
plt.ylabel("letak cluster")
plt.title("Jumlah Review per Cluster (Ringkasan Masalah)")
plt.tight_layout()
plt.show()
