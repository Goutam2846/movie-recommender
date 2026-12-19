import pickle
import numpy as np
from sklearn.metrics.pairwise import linear_kernel

from pathlib import Path

# Use full local model if present; otherwise use compact deploy_models/ (e.g. on Render)
MODEL_DIR = Path("models") if Path("models/movies.pkl").exists() else Path("deploy_models")

with open(MODEL_DIR / "movies.pkl", "rb") as f:
    movies = pickle.load(f)

with open(MODEL_DIR / "tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

# Precompute lowercase titles for instant searching
LOWER_TITLES = movies["title"].str.lower()
LANGUAGES = ["All"] + sorted(movies["language"].unique().tolist())


def search_titles(query, limit=10):
    """Fast autocomplete search (returns most popular matches first)."""
    q = query.strip().lower()
    if len(q) < 2:
        return []

    matches = movies[LOWER_TITLES.str.contains(q, regex=False, na=False)].head(limit)
    return [f"{row['title']} ({row['year']})" if row["year"] else row["title"] for _, row in matches.iterrows()]


def find_movie_index(query):
    """Find the most popular matching movie index."""
    q = query.strip().lower()
    if not q:
        return None

    # Allow format like "Inception (2010)" from autocomplete
    if q.endswith(")") and " (" in q:
        possible_title, possible_year = q[:-1].rsplit(" (", 1)
        if possible_year.isdigit() and len(possible_year) == 4:
            exact_with_year = movies[(LOWER_TITLES == possible_title) & (movies["year"] == possible_year)]
            if not exact_with_year.empty:
                return int(exact_with_year.index[0])

    # Exact match (movies are sorted by vote_count, so popular movie wins!)
    exact = movies[LOWER_TITLES == q]
    if not exact.empty:
        return int(exact.index[0])

    # Partial match fallback
    partial = movies[LOWER_TITLES.str.contains(q, regex=False, na=False)]
    if not partial.empty:
        return int(partial.index[0])

    return None


def recommend(query, language="All", top_n=8, min_votes=5):
    idx = find_movie_index(query)
    if idx is None:
        return None, []

    source = movies.iloc[idx]
    matched_info = {
        "title": source["title"],
        "year": source["year"],
        "language": source["language"],
    }

    # linear_kernel == cosine similarity for TF-IDF vectors, and much faster!
    scores = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    scores[idx] = -1.0  # Exclude the searched movie itself

    # Filter by minimum votes and language ("Same as movie" uses the searched movie's language)
    mask = movies["vote_count"].to_numpy() >= min_votes
    if language == "Same as movie":
        mask &= (movies["language"].to_numpy() == source["language"])
    elif language and language != "All":
        mask &= (movies["language"].to_numpy() == language)

    candidate_indices = np.flatnonzero(mask)
    if len(candidate_indices) == 0:
        return matched_info, []

    candidate_scores = scores[candidate_indices]
    k = min(top_n, len(candidate_indices))
    top_local = np.argpartition(candidate_scores, -k)[-k:]
    top_local = top_local[np.argsort(candidate_scores[top_local])[::-1]]
    top_indices = candidate_indices[top_local]

    results = []
    for i in top_indices:
        row = movies.iloc[i]
        poster_path = row["poster_path"]
        poster_url = f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else ""
        results.append({
            "title": row["title"],
            "year": row["year"],
            "language": row["language"],
            "genres": row["genres_text"],
            "overview": row["overview"][:220] + ("..." if len(row["overview"]) > 220 else ""),
            "rating": round(float(row["vote_average"]), 1),
            "votes": int(row["vote_count"]),
            "match": round(float(scores[i]) * 100, 1),
            "poster_url": poster_url,
        })

    return matched_info, results


if __name__ == "__main__":
    print("Testing Hindi recommendation for '3 Idiots':")
    info, recs = recommend("3 Idiots", language="Hindi", top_n=5)
    print(f"Found: {info}")
    for r in recs:
        print(f"  - {r['title']} ({r['year']}) [{r['language']}] | Match: {r['match']}% | Rating: {r['rating']}/10")

    print("\nTesting Tamil recommendation for 'Vikram':")
    info, recs = recommend("Vikram", language="Tamil", top_n=5)
    print(f"Found: {info}")
    for r in recs:
        print(f"  - {r['title']} ({r['year']}) [{r['language']}] | Match: {r['match']}% | Rating: {r['rating']}/10")