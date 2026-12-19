from flask import Flask, jsonify, render_template, request
from recommender import LANGUAGES, movies, recommend, search_titles

app = Flask(__name__)
TOTAL_MOVIES = f"{len(movies):,}"


@app.route("/suggest")
def suggest():
    q = request.args.get("q", "")
    return jsonify(search_titles(q, limit=10))


@app.route("/", methods=["GET", "POST"])
def home():
    query = ""
    selected_lang = "Same as movie"
    matched_info = None
    recommendations = []
    error = None

    if request.method == "POST":
        query = request.form.get("movie", "").strip()
        selected_lang = request.form.get("language", "Same as movie")

        if not query:
            error = "Please enter a movie title."
        else:
            matched_info, recommendations = recommend(query, language=selected_lang, top_n=8)
            if matched_info is None:
                error = f"No movie found matching '{query}'. Try another title!"
            elif not recommendations:
                error = f"No similar movies found in {selected_lang}. Try selecting 'All' languages."

    return render_template(
        "index.html",
        total_movies=TOTAL_MOVIES,
        languages=LANGUAGES,
        selected_lang=selected_lang,
        query=query,
        matched_info=matched_info,
        recommendations=recommendations,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)