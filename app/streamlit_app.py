from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from preprocessing import build_model_frame, load_raw_data
from recommend import recommend_for_user, watched_movies_for_user
from similarity import similar_movies_by_embedding


@st.cache_data
def load_data():
    movies, ratings, users = load_raw_data(ROOT / "data")
    movies_clean, users_clean, ratings_filtered, merged, rating_matrix = build_model_frame(
        movies, ratings, users
    )
    return movies_clean, users_clean, ratings_filtered, merged, rating_matrix


@st.cache_resource
def load_model():
    model_path = ROOT / "models" / "svd_model.joblib"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def thumbnail_data_uri(title: str, subtitle: str, accent: str) -> str:
    title = html.escape(title)
    subtitle = html.escape(subtitle)
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="320" height="480" viewBox="0 0 320 480">
      <defs>
        <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{accent}" />
          <stop offset="100%" stop-color="#111827" />
        </linearGradient>
      </defs>
      <rect width="320" height="480" rx="20" fill="url(#bg)" />
      <rect x="18" y="18" width="284" height="444" rx="16" fill="rgba(17,24,39,0.28)" stroke="rgba(255,255,255,0.18)" />
      <text x="28" y="72" fill="#f8fafc" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="700">SVD RECOMMENDER</text>
      <foreignObject x="28" y="112" width="264" height="230">
        <div xmlns="http://www.w3.org/1999/xhtml" style="color:#f8fafc;font-family:Arial, Helvetica, sans-serif;font-size:28px;font-weight:700;line-height:1.1;">
          {title}
        </div>
      </foreignObject>
      <foreignObject x="28" y="366" width="264" height="70">
        <div xmlns="http://www.w3.org/1999/xhtml" style="color:#d1d5db;font-family:Arial, Helvetica, sans-serif;font-size:18px;line-height:1.3;">
          {subtitle}
        </div>
      </foreignObject>
    </svg>
    """
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


GENRE_COLORS = {
    "Action": "#b91c1c",
    "Adventure": "#2563eb",
    "Animation": "#db2777",
    "Children's": "#f59e0b",
    "Comedy": "#ea580c",
    "Crime": "#334155",
    "Documentary": "#0f766e",
    "Drama": "#0891b2",
    "Fantasy": "#7c3aed",
    "Film-Noir": "#1f2937",
    "Horror": "#7f1d1d",
    "Musical": "#be185d",
    "Mystery": "#4338ca",
    "Romance": "#e11d48",
    "Sci-Fi": "#0ea5e9",
    "Thriller": "#1d4ed8",
    "War": "#64748b",
    "Western": "#92400e",
}


def movie_thumbnail(title: str, genres: str, year) -> str:
    primary_genre = (genres or "Unknown").split("|")[0]
    accent = GENRE_COLORS.get(primary_genre, "#dc2626")
    subtitle = f"{primary_genre} | {int(year) if pd.notna(year) else 'Year N/A'}"
    return thumbnail_data_uri(title, subtitle, accent)


def render_movie_row(items: pd.DataFrame, score_column: str, score_label: str) -> None:
    if items.empty:
        st.info("No movies to show for this user.")
        return

    columns = st.columns(min(len(items), 4))
    for idx, row in enumerate(items.itertuples(index=False)):
        col = columns[idx % len(columns)]
        with col:
            st.image(movie_thumbnail(row.Title, row.Genres, getattr(row, "Year", None)), width="stretch")
            st.caption(row.Title)
            score = getattr(row, score_column)
            st.write(f"{score_label}: `{score:.2f}`")
            st.write(f"Genres: `{row.Genres}`")


st.set_page_config(page_title="SVD Recommender", layout="wide")
st.title("SVD Recommender")

movies, users, ratings, merged, rating_matrix = load_data()
model = load_model()

if model is None:
    st.warning("Train the model first in the notebook or with `python src/train.py`.")
    st.stop()

tab_recs, tab_similar, tab_data = st.tabs(["Recommendations", "Similar Movies", "Data"])

with tab_recs:
    user_id = st.selectbox("User", sorted(ratings["UserID"].unique()))
    top_n = st.slider("Recommendations", min_value=5, max_value=30, value=10, step=5)
    watched_movies = watched_movies_for_user(int(user_id), ratings, movies, top_n=8)
    recommendations = recommend_for_user(model, int(user_id), ratings, movies, top_n=top_n)
    overlap_count = int(recommendations["MovieID"].isin(watched_movies["MovieID"]).sum())

    user_meta = users.loc[users["UserID"] == int(user_id)].head(1)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Watched movies", f"{len(ratings.loc[ratings['UserID'] == int(user_id)]):,}")
    col2.metric("Top recommendations", len(recommendations))
    col3.metric("Already watched in recs", overlap_count)
    if not user_meta.empty:
        col4.metric("Avg watched rating", f"{ratings.loc[ratings['UserID'] == int(user_id), 'Rating'].mean():.2f}")
        st.caption(
            f"User {int(user_id)} | {user_meta['Gender'].iloc[0]} | {user_meta['AgeGroup'].iloc[0]} | occupation {user_meta['Occupation'].iloc[0]}"
        )

    st.subheader("Previously watched movies")
    st.caption("These are the highest-rated recent watches we use as context when interpreting recommendations.")
    render_movie_row(watched_movies, "Rating", "User rating")
    with st.expander("View watched history table", expanded=False):
        st.dataframe(watched_movies, width="stretch", hide_index=True)

    st.subheader("Recommended for this user")
    st.caption("Watched titles are excluded before ranking, and the overlap counter above should stay at 0.")
    render_movie_row(recommendations.head(8), "predicted_rating", "Predicted rating")
    with st.expander("View full recommendation table", expanded=True):
        st.dataframe(recommendations, width="stretch", hide_index=True)

with tab_similar:
    movie_options = movies.sort_values("CleanTitle")[["MovieID", "CleanTitle"]]
    label_to_id = {
        f"{row.CleanTitle} ({row.MovieID})": int(row.MovieID)
        for row in movie_options.itertuples(index=False)
    }
    movie_label = st.selectbox("Movie", list(label_to_id))
    st.dataframe(
        similar_movies_by_embedding(model, movies, label_to_id[movie_label], top_n=10),
        width="stretch",
        hide_index=True,
    )

with tab_data:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ratings", f"{len(ratings):,}")
    col2.metric("Users", f"{ratings['UserID'].nunique():,}")
    col3.metric("Movies", f"{ratings['MovieID'].nunique():,}")
    col4.metric("Matrix sparsity", f"{rating_matrix.isna().mean().mean():.1%}")
    st.dataframe(merged.head(100), width="stretch", hide_index=True)
