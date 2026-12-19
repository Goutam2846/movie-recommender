import os
from functools import lru_cache
import requests

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
BASE_URL = "https://api.themoviedb.org/3"


@lru_cache(maxsize=512)
def get_ott_platforms(title, year="", region="IN"):
    """Return a list of OTT platforms (flatrate) streaming a movie in India."""
    if not TMDB_API_KEY:
        return []

    try:
        # 1. Find the movie's TMDB ID using title + year
        params = {"api_key": TMDB_API_KEY, "query": title}
        if year:
            params["year"] = year
        search_res = requests.get(f"{BASE_URL}/search/movie", params=params, timeout=4).json()
        results = search_res.get("results", [])
        if not results:
            return []
        movie_id = results[0]["id"]

        # 2. Fetch watch providers for India ("IN")
        prov_res = requests.get(
            f"{BASE_URL}/movie/{movie_id}/watch/providers",
            params={"api_key": TMDB_API_KEY},
            timeout=4,
        ).json()

        region_data = prov_res.get("results", {}).get(region, {})
        flatrate = region_data.get("flatrate", [])

        # Return up to 3 platform names + logo URLs
        platforms = []
        for p in flatrate[:3]:
            platforms.append({
                "name": p["provider_name"],
                "logo": f"https://image.tmdb.org/t/p/w92{p['logo_path']}" if p.get("logo_path") else "",
            })
        return platforms
    except Exception:
        return []


if __name__ == "__main__":
    print("Inception:", get_ott_platforms("Inception", "2010"))
    print("3 Idiots:", get_ott_platforms("3 Idiots", "2009"))