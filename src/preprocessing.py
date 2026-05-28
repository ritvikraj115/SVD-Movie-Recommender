from __future__ import annotations

from pathlib import Path

import pandas as pd


AGE_MAP = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}


def load_raw_data(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    users = pd.read_csv(data_dir / "users.csv")
    return movies, ratings, users


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    movies = movies.copy().drop_duplicates()
    movies["Year"] = movies["Title"].str.extract(r"\((\d{4})\)").astype("Int64")
    movies["CleanTitle"] = movies["Title"].str.replace(r"\s*\(\d{4}\)", "", regex=True).str.strip()
    movies["Genres"] = movies["Genres"].fillna("Unknown")
    movies["GenreList"] = movies["Genres"].str.split("|")
    movies["PrimaryGenre"] = movies["GenreList"].str[0]
    return movies


def clean_users(users: pd.DataFrame) -> pd.DataFrame:
    users = users.copy().drop_duplicates()
    users["Gender"] = users["Gender"].map({"M": "Male", "F": "Female"}).fillna(users["Gender"])
    users["AgeGroup"] = users["Age"].map(AGE_MAP).fillna("Unknown")
    return users


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    ratings = ratings.copy().drop_duplicates()
    ratings = ratings.dropna(subset=["UserID", "MovieID", "Rating"])
    ratings["UserID"] = ratings["UserID"].astype(int)
    ratings["MovieID"] = ratings["MovieID"].astype(int)
    ratings["Rating"] = ratings["Rating"].astype(float)
    ratings["RatedAt"] = pd.to_datetime(ratings["Timestamp"], unit="s")
    ratings = ratings[(ratings["Rating"] >= 1) & (ratings["Rating"] <= 5)]
    return ratings


def filter_sparse_interactions(
    ratings: pd.DataFrame,
    min_user_ratings: int = 20,
    min_movie_ratings: int = 25,
    max_rounds: int = 10,
) -> pd.DataFrame:
    filtered = ratings.copy()

    for _ in range(max_rounds):
        before = len(filtered)
        user_counts = filtered["UserID"].value_counts()
        movie_counts = filtered["MovieID"].value_counts()
        filtered = filtered[
            filtered["UserID"].isin(user_counts[user_counts >= min_user_ratings].index)
            & filtered["MovieID"].isin(movie_counts[movie_counts >= min_movie_ratings].index)
        ].copy()
        if len(filtered) == before:
            break

    return filtered.reset_index(drop=True)


def build_model_frame(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    users: pd.DataFrame,
    min_user_ratings: int = 20,
    min_movie_ratings: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    movies_clean = clean_movies(movies)
    users_clean = clean_users(users)
    ratings_clean = clean_ratings(ratings)
    ratings_filtered = filter_sparse_interactions(
        ratings_clean,
        min_user_ratings=min_user_ratings,
        min_movie_ratings=min_movie_ratings,
    )
    merged = ratings_filtered.merge(movies_clean, on="MovieID", how="left").merge(
        users_clean, on="UserID", how="left"
    )
    rating_matrix = ratings_filtered.pivot_table(
        index="UserID", columns="MovieID", values="Rating"
    )
    return movies_clean, users_clean, ratings_filtered, merged, rating_matrix


def save_processed_data(
    movies: pd.DataFrame,
    users: pd.DataFrame,
    ratings: pd.DataFrame,
    output_dir: str | Path = "data/processed",
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    movies.to_csv(output_dir / "movies_clean.csv", index=False)
    users.to_csv(output_dir / "users_clean.csv", index=False)
    ratings.to_csv(output_dir / "ratings_filtered.csv", index=False)
