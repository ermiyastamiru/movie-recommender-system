# Movie Recommender System 🎬

A collaborative-filtering recommender built from scratch in **NumPy**: biased matrix factorization (the "Funk SVD" approach popularized by the Netflix Prize), trained with stochastic gradient descent on **MovieLens 100K**.

## Model
Predicted rating = global mean + user bias + item bias + (user factors . item factors)

- 50 latent factors, L2 regularization on biases and factors
- SGD over shuffled ratings each epoch
- Evaluated with **RMSE** on a held-out 20% split and compared with a global-mean baseline
- Recommends the top-10 unseen movies for any user

## Run
```bash
pip install -r requirements.txt
python recommender.py            # downloads MovieLens 100K on first run
python recommender.py --user 42
```

## Roadmap
- [ ] Implicit-feedback ALS
- [ ] Ranking metrics (precision@k, NDCG)
- [ ] Hybrid model with movie genres / text embeddings

Dataset: F. Maxwell Harper and Joseph A. Konstan. The MovieLens Datasets: History and Context. ACM TiiS, 2015.
