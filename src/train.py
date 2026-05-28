from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import GridSearchCV, train_test_split

from evaluate import hit_rate_at_k, precision_recall_at_k, regression_metrics
from preprocessing import build_model_frame, load_raw_data, save_processed_data


FINAL_SVD_PARAMS = {
    "n_factors": 50,
    "n_epochs": 30,
    "lr_all": 0.005,
    "reg_all": 0.04,
    "biased": True,
    "random_state": 42,
}


def tune_svd(ratings: pd.DataFrame, cv: int = 3) -> GridSearchCV:
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["UserID", "MovieID", "Rating"]], reader)
    param_grid = {
        "n_factors": [50, 100],
        "n_epochs": [20, 30],
        "lr_all": [0.003, 0.005],
        "reg_all": [0.04, 0.08],
        "biased": [True],
        "random_state": [42],
    }
    search = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=cv, n_jobs=-1)
    search.fit(data)
    return search


def train_final_model(ratings: pd.DataFrame, params: dict):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["UserID", "MovieID", "Rating"]], reader)
    trainset = data.build_full_trainset()
    model = SVD(**params)
    model.fit(trainset)
    return model


def holdout_report(ratings: pd.DataFrame, params: dict, test_size: float = 0.2) -> dict[str, float]:
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["UserID", "MovieID", "Rating"]], reader)
    trainset, testset = train_test_split(data, test_size=test_size, random_state=42)
    model = SVD(**params)
    model.fit(trainset)
    predictions = model.test(testset)
    metrics = regression_metrics(predictions)
    precision, recall = precision_recall_at_k(predictions, k=10, threshold=4.0)
    metrics.update(
        {
            "precision_at_10": precision,
            "recall_at_10": recall,
            "hit_rate_at_10": hit_rate_at_k(predictions, k=10, threshold=4.0),
        }
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run the notebook tuning grid again. Default uses finalized notebook params.",
    )
    args = parser.parse_args()

    movies, ratings, users = load_raw_data("data")
    movies_clean, users_clean, ratings_filtered, _, _ = build_model_frame(movies, ratings, users)
    save_processed_data(movies_clean, users_clean, ratings_filtered)

    if args.tune:
        search = tune_svd(ratings_filtered)
        best_params = search.best_params["rmse"]
    else:
        best_params = FINAL_SVD_PARAMS

    metrics = holdout_report(ratings_filtered, best_params)
    model = train_final_model(ratings_filtered, best_params)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/svd_model.joblib")
    joblib.dump(best_params, "models/best_params.joblib")
    pd.DataFrame([metrics]).to_csv("reports/metrics.csv", index=False)
    print("Final params:", best_params)
    print("Metrics:", metrics)


if __name__ == "__main__":
    main()
