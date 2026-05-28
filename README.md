# SVD Recommender System

End-to-end MovieLens recommender using biased matrix factorization:

```text
r_ui = mu + b_u + b_i + p_u^T q_i
```

The Surprise `SVD` model learns the global mean, user bias, movie bias, user embeddings, and movie embeddings with regularization.

## Project Structure

```text
recommender-system/
├── data/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── recommend.py
│   ├── evaluate.py
│   ├── similarity.py
├── app/
│   ├── streamlit_app.py
├── models/
├── reports/
├── README.md
```

## Workflow

1. Open and run `notebooks/01_svd_recommender_model.ipynb` first.
2. Run preprocessing to clean movies, users, and ratings.
3. Build the user-rating matrix for analysis.
4. Filter users and movies with too few ratings.
5. Tune regularized biased SVD with cross-validation.
6. Evaluate with RMSE, MAE, precision@10, recall@10, hit-rate@10, and embedding cosine similarity.
7. Finalize the selected notebook parameters in `src/train.py`.
8. Save the trained model into `models/svd_model.joblib`.
9. Run the app:

```bash
streamlit run app/streamlit_app.py
```

## Script Training

The notebook is the main modeling surface and should be used to choose metrics and parameters.
After that, `src/train.py` uses the finalized notebook parameters by default:

```bash
python src/train.py
```

To intentionally repeat the tuning grid from code:

```bash
python src/train.py --tune
```

Current notebook-finalized parameters:

```python
{
    "n_factors": 50,
    "n_epochs": 30,
    "lr_all": 0.005,
    "reg_all": 0.04,
    "biased": True,
    "random_state": 42,
}
```

Outputs:

- `models/svd_model.joblib`
- `models/best_params.joblib`
- `reports/metrics.csv`
- `data/processed/*.csv`
