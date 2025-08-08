import sys
import pandas as pd
import matplotlib.pyplot as plt
from google_play_scraper import Sort, reviews
from transformers import pipeline
import torch

# Supaya bisa cetak karakter unicode
sys.stdout.reconfigure(encoding='utf-8')

# === Cek GPU ===
if torch.cuda.is_available():
    print(f"✅ GPU terdeteksi: {torch.cuda.get_device_name(0)}")
    device_id = 0
else:
    print("⚠ Tidak ada GPU, pakai CPU")
    device_id = -1

# === 1. Ambil review ===
result, _ = reviews(
    'com.telkomsel.telkomselcm',
    lang='id',
    country='id',
    sort=Sort.NEWEST,
    count=600
)
df = pd.DataFrame(result)

# === 2. Klasifikasi review ke 4 kategori ===
print("Memuat model BERT untuk klasifikasi...")
classifier = pipeline(
    "zero-shot-classification",
    model="joeddav/xlm-roberta-large-xnli",
    device=device_id  # 0 untuk GPU, -1 untuk CPU
)

labels = ["Masalah UI dan UX", "Keamanan", "Kinerja Aplikasi", "Biaya"]

kategori = []
for review in df['content'].dropna():
    res = classifier(review, candidate_labels=labels, multi_label=False)
    kategori.append(res['labels'][0])

df['kategori'] = kategori

# === 3. Distribusi kategori ===
print("\n📊 Distribusi kategori:")
print(df['kategori'].value_counts())

# === 4. Visualisasi ===
plt.figure(figsize=(8, 5))
df['kategori'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',   # Tampilkan persentase 1 desimal
    startangle=90,       # Mulai dari atas
    colors=['skyblue', 'lightcoral', 'lightgreen', 'gold']  # Opsional
)
plt.title("Distribusi Masalah Review MyTelkomsel")
plt.ylabel("")  # Hilangkan label sumbu Y
plt.tight_layout()
plt.show()

# === 5. Contoh review per kategori ===
for cat in labels:
    print(f"\n=== {cat} ===")
    sample = df[df['kategori'] == cat]['content'].head(3)
    for s in sample:
        print(" -", s)
        