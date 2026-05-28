from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def _inner_item_id(model, movie_id: int) -> int | None:
    try:
        return model.trainset.to_inner_iid(movie_id)
    except ValueError:
        try:
            return model.trainset.to_inner_iid(str(movie_id))
        except ValueError:
            return None


def similar_movies_by_embedding(
    model,
    movies: pd.DataFrame,
    movie_id: int,
    top_n: int = 10,
) -> pd.DataFrame:
    inner_id = _inner_item_id(model, movie_id)
    if inner_id is None:
        return pd.DataFrame()

    item_vectors = model.qi
    scores = cosine_similarity(item_vectors[inner_id].reshape(1, -1), item_vectors).ravel()
    best_inner_ids = np.argsort(scores)[::-1]

    rows = []
    for candidate_inner_id in best_inner_ids:
        raw_movie_id = int(model.trainset.to_raw_iid(candidate_inner_id))
        if raw_movie_id == movie_id:
            continue
        movie = movies[movies["MovieID"] == raw_movie_id].head(1)
        if movie.empty:
            continue
        rows.append(
            {
                "MovieID": raw_movie_id,
                "Title": movie["CleanTitle"].iloc[0] if "CleanTitle" in movie else movie["Title"].iloc[0],
                "Genres": movie["Genres"].iloc[0],
                "cosine_similarity": float(scores[candidate_inner_id]),
            }
        )
        if len(rows) == top_n:
            break

    return pd.DataFrame(rows)


def mean_positive_pair_similarity(model, ratings: pd.DataFrame, sample_users: int = 200) -> float:
    positive = ratings[ratings["Rating"] >= 4]
    users = positive["UserID"].drop_duplicates().head(sample_users)
    scores = []

    for user_id in users:
        movie_ids = positive.loc[positive["UserID"] == user_id, "MovieID"].tolist()
        inner_ids = [_inner_item_id(model, movie_id) for movie_id in movie_ids]
        inner_ids = [inner_id for inner_id in inner_ids if inner_id is not None]
        if len(inner_ids) < 2:
            continue
        vectors = model.qi[inner_ids]
        sim = cosine_similarity(vectors)
        upper = sim[np.triu_indices_from(sim, k=1)]
        scores.append(float(np.mean(upper)))

    return float(np.mean(scores)) if scores else 0.0
