import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Page Configuration
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# ------------------- Load Dataset -------------------
@st.cache_data
def load_data_and_compute_similarity():
    movies = pd.read_csv("top10K-TMDB-movies.csv")
    movies = movies[['id', 'title', 'overview']].dropna()
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['overview'])
    
    # Index mapping
    indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()
    return movies, tfidf_matrix, indices

movies, tfidf_matrix, indices = load_data_and_compute_similarity()

# ------------------- TMDB API Setup -------------------
API_KEY = "d9a1bb32cb6582181cdae7bfe8a53046"  # Replace with your TMDB API key
session = requests.Session()
retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retry)
session.mount("http://", adapter)
session.mount("https://", adapter)

def fetch_movie_details(movie_id):
    """Fetch poster, overview, and rating from TMDB API with graceful fallback"""
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Poster fallback
        poster_path = data.get("poster_path")
        poster = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else "https://via.placeholder.com/250x375.png?text=No+Image"

        # Overview fallback
        overview = data.get("overview")
        if not overview:
            overview = "Overview not available."

        # Rating fallback
        rating = data.get("vote_average")
        if not rating:
            rating = "N/A"

        return poster, overview, rating

    except Exception:
        # Fallback for network/API errors
        poster = "https://via.placeholder.com/250x375.png?text=No+Image"
        overview = "Overview not available."
        rating = "N/A"
        return poster, overview, rating

# ------------------- Recommendation Function -------------------
def get_recommendations(title, tfidf_matrix=tfidf_matrix, top_n=5):
    """Get top N similar movies based on cosine similarity"""
    if title not in indices:
        return []
    idx = indices[title]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]
    # Compute similarity only for the selected movie against all others
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_scores = list(enumerate(sim_scores))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # exclude itself
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices]

# ------------------- Streamlit UI -------------------
# Custom CSS for styling
st.markdown("""
    <style>
    .movie-card {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        margin-bottom: 20px;
        text-align: center;
        height: 100%;
    }
    .movie-title {
        color: #E50914;
        font-size: 1.1em;
        font-weight: bold;
        margin-top: 10px;
        margin-bottom: 5px;
    }
    .movie-rating {
        color: #FFD700;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .movie-overview {
        color: #DDDDDD;
        font-size: 0.85em;
        text-align: left;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🎬 Movie Recommendation System")
st.write("Find movies similar to your favorites!")

# Main page search bar
search_query = st.text_input("Enter movie name:", placeholder="e.g., Inception")
find_button = st.button("Find", type="primary")

# Random movie suggestions
suggestions = movies['title'].sample(5).tolist()
st.markdown(f"<p style='color: #888; font-size: 0.9em;'>💡 <b>Suggestions:</b> {', '.join(suggestions)}</p>", unsafe_allow_html=True)

# Sidebar for settings
st.sidebar.header("⚙️ Settings")
top_n = st.sidebar.slider("Number of recommendations:", min_value=1, max_value=10, value=5)

if find_button and search_query:
    with st.spinner('Fetching recommendations...'):
        # Case-insensitive partial match to find the actual title
        movie_match = movies[movies['title'].str.contains(search_query, case=False, na=False)]
        
        if movie_match.empty:
            st.error("Movie not found in dataset! Please try another name.")
        else:
            # Use the best match
            matched_title = movie_match.iloc[0]['title']
            
            # If the exact match exists ignoring case, prioritize it over partial match
            exact_matches = movies[movies['title'].str.lower() == search_query.lower()]
            if not exact_matches.empty:
                matched_title = exact_matches.iloc[0]['title']

            st.success(f"Showing results for: **{matched_title}**")
            
            recommendations = get_recommendations(matched_title, top_n=top_n)
            
            if len(recommendations) == 0:
                st.warning("No recommendations available for this movie.")
            else:
                st.subheader(f"Recommendations for **{matched_title}**:")
            
            # Create grid layout using columns (up to 5 columns per row)
            num_cols = min(top_n, 5)
            for i in range(0, len(recommendations), num_cols):
                cols = st.columns(num_cols)
                batch = recommendations.iloc[i:i+num_cols]
                
                for col, (_, row) in zip(cols, batch.iterrows()):
                    with col:
                        poster, overview, rating = fetch_movie_details(row['id'])
                        # Truncate overview if too long
                        short_overview = overview[:150] + "..." if len(overview) > 150 else overview
                        
                        st.markdown(f"""
                            <div class="movie-card">
                                <img src="{poster}" width="100%" style="border-radius: 8px; max-height: 350px; object-fit: cover;">
                                <div class="movie-title">{row['title']}</div>
                                <div class="movie-rating">⭐ {rating}/10</div>
                                <div class="movie-overview">{short_overview}</div>
                            </div>
                        """, unsafe_allow_html=True)
