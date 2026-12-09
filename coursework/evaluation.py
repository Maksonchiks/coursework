from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(
        1 / np.log2(position + 1)
        for position, item in enumerate(ranked[:k], start=1)
        if item in relevant
    )
    ideal = min(k, len(relevant))
    if not ideal:
        return 0.0
    idcg = sum(1 / np.log2(position + 1) for position in range(1, ideal + 1))
    return dcg / idcg


def _negative_candidates(ds, user_id, relevant, count, rng):
    forbidden = set(ds.train[user_id]) | set(ds.validation[user_id]) | set(relevant)
    all_items = np.arange(ds.n_items, dtype=int)
    if forbidden:
        forbidden_array = np.fromiter(forbidden, dtype=int)
        available = np.setdiff1d(all_items, forbidden_array, assume_unique=False)
    else:
        available = all_items
    if len(available) == 0:
        return []
    sample_size = min(int(count), len(available))
    return rng.choice(available, size=sample_size, replace=False).astype(int).tolist()


def evaluate_models(models, ds, k=10, max_users=300, negatives_per_user=100, random_state=42, progress_callback=None):
    rng = np.random.default_rng(random_state)
    eligible = np.array([u for u in range(ds.n_users) if ds.test[u]], dtype=int)
    if max_users and len(eligible) > max_users:
        eligible = rng.choice(eligible, size=max_users, replace=False)

    # Одинаковые кандидаты для всех моделей внутри одного эксперимента.
    # Иначе результаты нельзя считать корректно сравнимыми.
    prepared_cases = []
    for user_id in eligible:
        user_id = int(user_id)
        relevant = set(ds.test[user_id])
        negatives = _negative_candidates(ds, user_id, relevant, negatives_per_user, rng)
        prepared_cases.append((user_id, relevant, list(relevant) + negatives))

    rows = []
    for index, (name, model) in enumerate(models.items(), start=1):
        precisions = []
        recalls = []
        f1_values = []
        ndcg_values = []
        times = []

        for user_id, relevant, candidates in prepared_cases:

            started = time.perf_counter()
            ranked = [item for item, _ in model.recommend(user_id, k, candidates)]
            times.append((time.perf_counter() - started) * 1000)

            hits = len(set(ranked) & relevant)
            precision = hits / k
            recall = hits / len(relevant) if relevant else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

            precisions.append(precision)
            recalls.append(recall)
            f1_values.append(f1)
            ndcg_values.append(ndcg_at_k(ranked, relevant, k))

        rows.append(
            {
                "Модель": name,
                f"Precision@{k}": float(np.mean(precisions)),
                f"Recall@{k}": float(np.mean(recalls)),
                f"F1@{k}": float(np.mean(f1_values)),
                f"NDCG@{k}": float(np.mean(ndcg_values)),
                "Время обучения, с": float(model.fit_seconds),
                "Время рекомендации, мс": float(np.mean(times)),
                "Пользователей в оценке": int(len(eligible)),
            }
        )
        if progress_callback is not None:
            progress_callback(name, index, len(models))
    return pd.DataFrame(rows)


def save_metrics(df, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
