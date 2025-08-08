import pandas as pd
import subprocess

def ollama_query(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3.2:3b", prompt],
        capture_output=True, text=True
    )
    return result.stdout.strip()

# Baca file hasil clustering
df = pd.read_csv("clustered_reviews.csv")

# List untuk simpan hasil kesimpulan per cluster
summaries = []

for cluster_id in sorted(df['cluster'].unique()):
    # Ambil 20 review contoh dari cluster ini
    sample_reviews = df[df['cluster'] == cluster_id]['content'].head(20).tolist()
    joined_reviews = "\n".join(sample_reviews)

    # Prompt ke LLM
    prompt = f"""
    Berikut adalah beberapa review pengguna aplikasi MyTelkomsel:

    {joined_reviews}

    Berdasarkan review di atas, buatkan satu kesimpulan singkat maksimal 5 kata yang merangkum masalah utama pada cluster ini.
    """
    result = ollama_query(prompt)

    # Simpan hasil
    summaries.append({
        "cluster": cluster_id,
        "summary": result
    })

# Buat DataFrame untuk hasil akhir
summary_df = pd.DataFrame(summaries)

# Simpan ke CSV
summary_df.to_csv("cluster_summaries.csv", index=False)

print("Ringkasan per cluster:")
print(summary_df)
