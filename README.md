# Movie Recommender

A content-based Movie Recommendation System built with **Python, Flask, HTML/CSS, and scikit-learn** using the **Full TMDB Movies Dataset** from Kaggle.

## Features
- **674,573 movies** across **English and all major Indian languages** (Hindi, Tamil, Telugu, Malayalam, Kannada, Bengali, Marathi, Odia, Punjabi, Gujarati, Assamese, Urdu, Nepali)
- Fast on-the-fly **TF-IDF + Cosine Similarity** recommendations
- Auto-detects the searched movie's language and recommends movies in the same language (with a dropdown to switch languages)
- Live search autocomplete (`/suggest`)
- Movie posters, ratings, match percentages, and **Where to Watch (OTT)** links (JustWatch India)

## How to Run Locally

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset from Kaggle into data/
python get_data.py

# 4. Build the TF-IDF model
python train_model.py

# 5. Start the web app
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.