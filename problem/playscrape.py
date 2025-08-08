# Aktifkan venv dengan: gplayenv\Scripts\activate

import sys
import pandas as pd
import matplotlib.pyplot as plt
from google_play_scraper import Sort, reviews

# Supaya bisa cetak karakter unicode
sys.stdout.reconfigure(encoding='utf-8')

# Ambil 600 review
result, _ = reviews(
    'com.telkomsel.telkomselcm',
    lang='id',
    country='id',
    sort=Sort.NEWEST,
    count=600,
)

# Buat DataFrame
df = pd.DataFrame(result)

# Simpan ke CSV
df.to_csv('mytelkomsel_reviews.csv', index=False, encoding='utf-8-sig')
print("Data review berhasil disimpan ke mytelkomsel_reviews.csv")

# Hitung distribusi rating
rating_counts = df['score'].value_counts().sort_index()
average_rating = df['score'].mean()
print(f"Rata-rata rating total: {average_rating:.2f}")

# --------- Plot 1: Distribusi rating ---------
plt.figure(figsize=(8, 5))
plt.bar(rating_counts.index.astype(str), rating_counts.values)
plt.title("Distribusi Rating Aplikasi MyTelkomsel")
plt.xlabel("Rating (1–5)")
plt.ylabel("Jumlah Review")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# --------- Plot 2: Rata-rata rating per minggu ---------

# Pastikan kolom tanggal dalam format datetime
df['at'] = pd.to_datetime(df['at'])

# Kelompokkan berdasarkan minggu, lalu hitung rata-rata rating
weekly_avg = df.set_index('at').resample('W')['score'].mean()

# Plot grafik garis
plt.figure(figsize=(10, 5))
weekly_avg.plot(marker='o')
plt.title("Rata-rata Rating per Minggu")
plt.xlabel("Minggu")
plt.ylabel("Rata-rata Rating")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


# Cetak hasil
"""
for review in all_reviews:
    print("Review:", review.get('content'))
    print("Rating:", review.get('score'))
    print("Date:", review.get('at'))
    print("Version:", review.get('appVersion') or review.get('reviewCreatedVersion'))
    print("-" * 50)

"""