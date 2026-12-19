import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Map ISO language codes to readable names
INDIAN_AND_ENGLISH = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "or": "Odia",
    "as": "Assamese",
    "ur": "Urdu",
    "sa": "Sanskrit",
    "kok": "Konkani",
    "ne": "Nepali",
    "sd": "Sindhi",
    "ks": "Kashmiri",
}

print("Loading data/TMDB_movie_dataset.csv (this takes a few seconds)...")
cols = [
    "title", "vote_average", "vote_count", "status", "release_date",
    "adult", "original_language", "overview", "tagline",
    "genres", "keywords", "production_countries", "poster_path"
]
df = pd.read_csv("data/TMDB_movie_dataset.csv", usecols=cols, low_memory=False)
print("Total rows loaded:", len(df))

# Filter: Released, non-adult, English or Indian languages (or produced in India)
df = df[df["status"] == "Released"]
df = df[df["adult"] == False]

is_target_lang = df["original_language"].isin(INDIAN_AND_ENGLISH.keys())
is_indian_prod = df["production_countries"].fillna("").str.contains("India", case=False)
df = df[is_target_lang | is_indian_prod].copy()

# Clean text fields
for col in ["title", "overview", "tagline", "genres", "keywords", "release_date", "poster_path"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

# Remove rows with no title or no plot/genre info
df = df[df["title"] != ""]
df = df[(df["overview"] != "") | (df["genres"] != "")]

# Keep the most-voted entry if duplicate title + release_date exists
df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
df["year"] = df["release_date"].str[:4]
df = df.sort_values("vote_count", ascending=False)
df = df.drop_duplicates(subset=["title", "year"]).reset_index(drop=True)

# Readable language label
df["language"] = df["original_language"].map(INDIAN_AND_ENGLISH).fillna(
    df["original_language"].str.upper()
)

# Clean display columns
df["genres_text"] = df["genres"].replace("", "Unknown")
df["cast_text"] = df["language"]  # Placeholder until cast data is added
df["director_text"] = df["language"]

# Build weighted "tags" for ML matching
def clean_csv_tags(text):
    return " ".join(part.strip().replace(" ", "").lower() for part in text.split(",") if part.strip())

df["tags"] = (
    df["overview"].str.lower()
    + " " + df["tagline"].str.lower()
    + " " + (df["genres"].apply(clean_csv_tags) + " ") * 2
    + " " + (df["keywords"].apply(clean_csv_tags) + " ") * 2
    + " " + df["original_language"].str.lower()
)

print(f"\nFiltered movies kept: {len(df):,}")
print("\nTop languages in your recommender:")
print(df["language"].value_counts().head(15))

# Train TF-IDF vectorizer (float32 keeps memory small & fast!)
print("\nBuilding TF-IDF matrix...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", dtype=np.float32)
tfidf_matrix = vectorizer.fit_transform(df["tags"])

# Save to models/
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

movie_data = df[[
    "title", "year", "language", "genres_text",
    "overview", "vote_average", "vote_count", "poster_path"
]]

with open(models_dir / "movies.pkl", "wb") as f:
    pickle.dump(movie_data, f)

with open(models_dir / "tfidf_matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)

print(f"\nDone! Saved {len(movie_data):,} movies and TF-IDF matrix {tfidf_matrix.shape} to models/")