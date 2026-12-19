import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

INDIAN_LANGS = {
    "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam",
    "kn": "Kannada", "bn": "Bengali", "mr": "Marathi", "pa": "Punjabi",
    "gu": "Gujarati", "or": "Odia", "as": "Assamese", "ur": "Urdu",
    "sa": "Sanskrit", "kok": "Konkani", "ne": "Nepali", "sd": "Sindhi",
    "ks": "Kashmiri",
}
ALL_LANGS = {"en": "English", **INDIAN_LANGS}

print("Loading CSV...")
cols = [
    "title", "vote_average", "vote_count", "status", "release_date",
    "adult", "original_language", "overview", "tagline",
    "genres", "keywords", "production_countries", "poster_path"
]
df = pd.read_csv("data/TMDB_movie_dataset.csv", usecols=cols, low_memory=False)
df = df[(df["status"] == "Released") & (df["adult"] == False)].copy()

is_target = df["original_language"].isin(ALL_LANGS.keys())
is_india = df["production_countries"].fillna("").str.contains("India", case=False)
df = df[is_target | is_india].copy()

for col in ["title", "overview", "tagline", "genres", "keywords", "release_date", "poster_path"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

df = df[(df["title"] != "") & ((df["overview"] != "") | (df["genres"] != ""))]
df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
df["year"] = df["release_date"].str[:4]
df = df.sort_values("vote_count", ascending=False).drop_duplicates(subset=["title", "year"])

# Keep top 20,000 English movies + Indian movies with at least 2 votes
en_df = df[df["original_language"] == "en"].head(20000)
in_df = df[(df["original_language"] != "en") & (df["vote_count"] >= 2)]
df = pd.concat([en_df, in_df], ignore_index=True)
df = df.sort_values("vote_count", ascending=False).reset_index(drop=True)

df["language"] = df["original_language"].map(ALL_LANGS).fillna(df["original_language"].str.upper())
df["genres_text"] = df["genres"].replace("", "Unknown")

def clean_csv_tags(text):
    return " ".join(p.strip().replace(" ", "").lower() for p in text.split(",") if p.strip())

df["tags"] = (
    df["overview"].str.lower()
    + " " + df["tagline"].str.lower()
    + " " + (df["genres"].apply(clean_csv_tags) + " ") * 2
    + " " + (df["keywords"].apply(clean_csv_tags) + " ") * 2
    + " " + df["original_language"].str.lower()
)

vectorizer = TfidfVectorizer(max_features=8000, stop_words="english", dtype=np.float32)
tfidf_matrix = vectorizer.fit_transform(df["tags"])

out_dir = Path("deploy_models")
out_dir.mkdir(exist_ok=True)

movie_data = df[["title", "year", "language", "genres_text", "overview", "vote_average", "vote_count", "poster_path"]]

with open(out_dir / "movies.pkl", "wb") as f:
    pickle.dump(movie_data, f)
with open(out_dir / "tfidf_matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)

m_mb = (out_dir / "movies.pkl").stat().st_size / (1024 * 1024)
t_mb = (out_dir / "tfidf_matrix.pkl").stat().st_size / (1024 * 1024)
print(f"Deploy model ready: {len(movie_data):,} movies")
print(f"  deploy_models/movies.pkl:       {m_mb:.1f} MB")
print(f"  deploy_models/tfidf_matrix.pkl: {t_mb:.1f} MB")