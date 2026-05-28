from __future__ import annotations

import pandas as pd


def watched_movies_for_user(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 12,
) -> pd.DataFrame:
    watched = ratings.loc[ratings["UserID"] == user_id].copy()
    if watched.empty:
        return pd.DataFrame(columns=["MovieID", "Title", "Genres", "Rating", "RatedAt"])

    watched = watched.merge(
        movies[["MovieID", "CleanTitle", "Title", "Genres", "Year"]],
        on="MovieID",
        how="left",
    )
    watched["Title"] = watched["CleanTitle"].fillna(watched["Title"])
    watched = watched.sort_values(["Rating", "RatedAt"], ascending=[False, False])
    return watched[["MovieID", "Title", "Genres", "Rating", "RatedAt", "Year"]].head(top_n).reset_index(
        drop=True
    )


def recommend_for_user(
    model,
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    watched = set(ratings.loc[ratings["UserID"] == user_id, "MovieID"])
    candidates = movies.loc[~movies["MovieID"].isin(watched), "MovieID"].unique()

    rows = []
    for movie_id in candidates:
        pred = model.predict(user_id, int(movie_id))
        movie = movies[movies["MovieID"] == movie_id].head(1)
        if movie.empty:
            continue
        rows.append(
            {
                "MovieID": int(movie_id),
                "Title": movie["CleanTitle"].iloc[0] if "CleanTitle" in movie else movie["Title"].iloc[0],
                "Genres": movie["Genres"].iloc[0],
                "Year": movie["Year"].iloc[0] if "Year" in movie else None,
                "predicted_rating": float(pred.est),
            }
        )

    recommendations = (
        pd.DataFrame(rows)
        .loc[lambda df: ~df["MovieID"].isin(watched)]
        .sort_values("predicted_rating", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return recommendations
