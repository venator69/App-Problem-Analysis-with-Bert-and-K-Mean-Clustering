import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Baca CSV
df = pd.read_csv("mytelkomsel_reviews.csv")

# Inisialisasi Stemmer
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Preprocessing: lower, stemming
df['cleaned'] = df['content'].astype(str).str.lower().apply(stemmer.stem)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned'])

# K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

# Simpan hasil
df.to_csv("clustered_reviews.csv", index=False)

# Lihat hasil
print(df.groupby('cluster').size())
