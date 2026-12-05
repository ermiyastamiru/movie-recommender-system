"""Movie recommender: biased matrix factorization (Funk SVD) trained with SGD on MovieLens 100K.

    python recommender.py              # train, evaluate, recommend for user 1
    python recommender.py --user 42
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def load_movielens(folder="data"):
    root = Path(folder) / "ml-100k"
    if not root.exists():
        print("Downloading MovieLens 100K ...")
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(folder)
    ratings = pd.read_csv(root / "u.data", sep="\t", names=["user", "item", "rating", "ts"])
    movies = pd.read_csv(root / "u.item", sep="|", encoding="latin-1", header=None, usecols=[0, 1], names=["item", "title"])
    return ratings, movies


class MatrixFactorization:
    def __init__(self, n_factors=50, lr=0.01, reg=0.05, epochs=30, seed=42):
        self.k, self.lr, self.reg, self.epochs = n_factors, lr, reg, epochs
        self.rng = np.random.default_rng(seed)

    def fit(self, users, items, ratings, n_users, n_items):
        self.mu = ratings.mean()
        self.bu, self.bi = np.zeros(n_users), np.zeros(n_items)
        self.P = self.rng.normal(0, 0.1, (n_users, self.k))
        self.Q = self.rng.normal(0, 0.1, (n_items, self.k))
        for epoch in range(self.epochs):
            for idx in self.rng.permutation(len(ratings)):
                u, i, r = users[idx], items[idx], ratings[idx]
                err = r - self._predict_one(u, i)
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                pu = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * pu - self.reg * self.Q[i])
        return self

    def _predict_one(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + self.P[u] @ self.Q[i]

    def predict(self, users, items):
        pred = self.mu + self.bu[users] + self.bi[items] + np.sum(self.P[users] * self.Q[items], axis=1)
        return np.clip(pred, 1, 5)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args()

    ratings, movies = load_movielens()
    n_users, n_items = ratings.user.max() + 1, ratings.item.max() + 1
    test = ratings.sample(frac=0.2, random_state=42)
    train = ratings.drop(test.index)

    baseline = rmse(test.rating, np.full(len(test), train.rating.mean()))
    model = MatrixFactorization(epochs=args.epochs).fit(
        train.user.values, train.item.values, train.rating.values.astype(float), n_users, n_items)
    score = rmse(test.rating, model.predict(test.user.values, test.item.values))
    print(f"Test RMSE - global-mean baseline: {baseline:.4f}   matrix factorization: {score:.4f}")

    seen = set(ratings.loc[ratings.user == args.user, "item"])
    candidates = np.array([i for i in movies.item if i not in seen])
    scores = model.predict(np.full(len(candidates), args.user), candidates)
    top = candidates[np.argsort(-scores)[:10]]
    print(f"\nTop 10 recommendations for user {args.user}:")
    for rank, item in enumerate(top, 1):
        print(f"{rank:2d}. {movies.set_index('item').title[item]}")


if __name__ == "__main__":
    main()
