from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.tree import DecisionTreeClassifier


MODEL_META = {
    "Random": {
        "family": "Контрольная",
        "short": "Случайная выдача",
        "suitability": "Низкая",
        "reason": "Контрольная нижняя граница: модель не учитывает предпочтения пользователя.",
    },
    "Popularity": {
        "family": "Baseline",
        "short": "Популярность",
        "suitability": "Низкая",
        "reason": "Показывает популярные фильмы всем пользователям почти одинаково.",
    },
    "User-Based CF": {
        "family": "Коллаборативная",
        "short": "Похожие пользователи",
        "suitability": "Высокая",
        "reason": "Ищет пользователей с похожей историей и использует их предпочтения.",
    },
    "Item-Based CF": {
        "family": "Коллаборативная",
        "short": "Похожие фильмы",
        "suitability": "Высокая",
        "reason": "Рекомендует фильмы, которые выбирали вместе с фильмами из истории пользователя.",
    },
    "SVD": {
        "family": "Факторизация",
        "short": "Скрытые факторы",
        "suitability": "Высокая",
        "reason": "Сжимает матрицу взаимодействий и сравнивает пользователя и фильм в скрытом пространстве.",
    },
    "K-Means": {
        "family": "Кластеризация",
        "short": "Группы интересов",
        "suitability": "Средняя",
        "reason": "Объединяет пользователей в группы и рекомендует популярное внутри группы.",
    },
    "Naive Bayes": {
        "family": "Классификация",
        "short": "Вероятностная модель",
        "suitability": "Низкая",
        "reason": "Полезен для сравнения, но предположение о независимости признаков плохо соответствует рекомендациям.",
    },
    "Logistic Regression": {
        "family": "Классификация",
        "short": "Линейная модель",
        "suitability": "Средняя",
        "reason": "Оценивает вероятность интереса по признакам, но ограничена линейной зависимостью.",
    },
    "Decision Tree": {
        "family": "Классификация",
        "short": "Одиночное дерево",
        "suitability": "Средняя",
        "reason": "Улавливает нелинейные правила, но одиночное дерево чувствительно к переобучению.",
    },
    "Random Forest": {
        "family": "Ансамбль",
        "short": "Ансамбль деревьев",
        "suitability": "Высокая",
        "reason": "Усредняет множество деревьев и устойчивее одиночного Decision Tree.",
    },
    "Gradient Boosting": {
        "family": "Ансамбль",
        "short": "Бустинг деревьев",
        "suitability": "Высокая",
        "reason": "Последовательно исправляет ошибки предыдущих деревьев и учитывает нелинейные зависимости.",
    },
}

MODEL_ORDER = list(MODEL_META.keys())


class BaseRecommender:
    name = "Base"

    def recommend(self, user_id: int, n: int = 10, candidate_ids=None):
        if candidate_ids is None:
            candidate_ids = range(self.n_items)
        seen = self.seen[user_id]
        candidates = [int(i) for i in candidate_ids if int(i) not in seen]
        scores = self.score_items(user_id, candidates)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]

    def score_items(self, user_id: int, items):
        raise NotImplementedError


class RandomRecommender(BaseRecommender):
    name = "Random"

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        # Детерминированный псевдослучайный балл: одинаковый результат между запусками.
        mod = 2_147_483_647
        return {
            int(i): float(((int(i) * 1_103_515_245 + int(user_id) * 12_345 + self.seed) % mod) / mod)
            for i in items
        }


class PopularityRecommender(BaseRecommender):
    name = "Popularity"

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        flat = np.concatenate([np.asarray(x, dtype=int) for x in ds.train if x])
        counts = np.bincount(flat, minlength=ds.n_items).astype(np.float32)
        self.pop = counts / (counts.max() or 1)
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        return {int(i): float(self.pop[int(i)]) for i in items}


class UserCFRecommender(BaseRecommender):
    name = "User-Based CF"

    def __init__(self, n_neighbors=35):
        self.n_neighbors = n_neighbors

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        X = ds.train_matrix().tocsr()
        k = min(self.n_neighbors + 1, ds.n_users)
        nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k, n_jobs=-1)
        nn.fit(X)
        dist, inds = nn.kneighbors(X, return_distance=True)
        self.neighbors = []
        for u in range(ds.n_users):
            cur = []
            for d, v in zip(dist[u], inds[u]):
                v = int(v)
                if v == u:
                    continue
                similarity = max(0.0, 1.0 - float(d))
                if similarity > 0:
                    cur.append((v, similarity))
            self.neighbors.append(cur)
        self.pop = PopularityRecommender().fit(ds)
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        wanted = set(int(i) for i in items)
        score = defaultdict(float)
        norm = defaultdict(float)
        for other_user, sim in self.neighbors[user_id]:
            for item in self.ds.train[other_user]:
                if item in wanted:
                    score[item] += sim
                    norm[item] += abs(sim)
        result = {}
        for item in wanted:
            cf_score = score[item] / norm[item] if norm[item] else 0.0
            result[item] = float(cf_score + 0.02 * self.pop.pop[item])
        return result


class ItemCFRecommender(BaseRecommender):
    name = "Item-Based CF"

    def __init__(self, n_neighbors=35):
        self.n_neighbors = n_neighbors

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        X = ds.train_matrix()
        item_user = X.T.tocsr()
        k = min(self.n_neighbors + 1, ds.n_items)
        nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k, n_jobs=-1)
        nn.fit(item_user)
        dist, inds = nn.kneighbors(item_user, return_distance=True)
        self.neighbors = []
        for i in range(ds.n_items):
            cur = []
            for d, j in zip(dist[i], inds[i]):
                j = int(j)
                if j == i:
                    continue
                similarity = max(0.0, 1.0 - float(d))
                if similarity > 0:
                    cur.append((j, similarity))
            self.neighbors.append(cur)
        self.pop = PopularityRecommender().fit(ds)
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        wanted = set(int(i) for i in items)
        score = defaultdict(float)
        for seen_item in self.ds.train[user_id]:
            for item, similarity in self.neighbors[seen_item]:
                if item in wanted:
                    score[item] += similarity
        return {item: float(score.get(item, 0.0) + 0.02 * self.pop.pop[item]) for item in wanted}


class SVDRecommender(BaseRecommender):
    name = "SVD"

    def __init__(self, latent_dim=48, random_state=42):
        self.latent_dim = latent_dim
        self.random_state = random_state

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        X = ds.train_matrix().astype(np.float32)
        self.svd = TruncatedSVD(
            n_components=min(self.latent_dim, ds.n_items - 1),
            random_state=self.random_state,
        )
        self.user_emb = normalize(self.svd.fit_transform(X).astype(np.float32))
        self.item_emb = normalize(self.svd.components_.T.astype(np.float32))
        self.pop = PopularityRecommender().fit(ds)
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        if not items:
            return {}
        items = np.asarray(items, dtype=int)
        latent = self.item_emb[items] @ self.user_emb[user_id]
        scores = 0.96 * latent + 0.04 * self.pop.pop[items]
        return {int(i): float(v) for i, v in zip(items, scores)}


class KMeansRecommender(BaseRecommender):
    name = "K-Means"

    def __init__(self, n_clusters=12, latent_dim=28, random_state=42):
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim
        self.random_state = random_state

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        X = ds.train_matrix().astype(np.float32)
        self.svd = TruncatedSVD(
            n_components=min(self.latent_dim, ds.n_items - 1),
            random_state=self.random_state,
        )
        users = self.svd.fit_transform(X)
        self.kmeans = MiniBatchKMeans(
            n_clusters=min(self.n_clusters, ds.n_users),
            random_state=self.random_state,
            n_init=5,
            batch_size=512,
        )
        self.labels = self.kmeans.fit_predict(users)
        self.cluster_scores = np.zeros((self.kmeans.n_clusters, ds.n_items), dtype=np.float32)
        for u, user_items in enumerate(ds.train):
            if user_items:
                self.cluster_scores[self.labels[u], user_items] += 1
        maximum = self.cluster_scores.max(axis=1, keepdims=True)
        maximum[maximum == 0] = 1
        self.cluster_scores /= maximum
        self.pop = PopularityRecommender().fit(ds)
        self.fit_seconds = time.perf_counter() - t
        return self

    def score_items(self, user_id, items):
        cluster = self.labels[user_id]
        return {
            int(i): float(0.9 * self.cluster_scores[cluster, int(i)] + 0.1 * self.pop.pop[int(i)])
            for i in items
        }


class PairwiseClassifierRecommender(BaseRecommender):
    """Общая подготовка признаков для классических ML-классификаторов."""

    estimator_name = "Classifier"

    def __init__(self, latent_dim=28, max_pairs=90_000, random_state=42):
        self.latent_dim = latent_dim
        self.max_pairs = max_pairs
        self.random_state = random_state

    def make_estimator(self):
        raise NotImplementedError

    def fit(self, ds):
        t = time.perf_counter()
        self.ds = ds
        self.n_items = ds.n_items
        self.seen = [set(x) for x in ds.train]
        rng = np.random.default_rng(self.random_state)

        Xmat = ds.train_matrix().astype(np.float32)
        self.user_activity = np.asarray(Xmat.sum(axis=1)).ravel().astype(np.float32)
        self.item_pop = np.asarray(Xmat.sum(axis=0)).ravel().astype(np.float32)

        self.svd = TruncatedSVD(
            n_components=min(self.latent_dim, ds.n_items - 1),
            random_state=self.random_state,
        )
        self.user_emb = self.svd.fit_transform(Xmat).astype(np.float32)
        self.item_emb = self.svd.components_.T.astype(np.float32)
        self.user_emb_norm = normalize(self.user_emb)
        self.item_emb_norm = normalize(self.item_emb)
        self.user_mean_pop = np.array(
            [self.item_pop[user_items].mean() if user_items else 0 for user_items in ds.train],
            dtype=np.float32,
        )

        positive = []
        users = rng.permutation(np.arange(ds.n_users))
        max_positive = self.max_pairs // 2
        for u in users:
            for item in ds.validation[u]:
                positive.append((int(u), int(item)))
                if len(positive) >= max_positive:
                    break
            if len(positive) >= max_positive:
                break

        negative = []
        for u, _ in positive:
            forbidden = set(ds.train[u]) | set(ds.validation[u]) | set(ds.test[u])
            while True:
                item = int(rng.integers(0, ds.n_items))
                if item not in forbidden:
                    negative.append((u, item))
                    break

        pairs = positive + negative
        y = np.r_[
            np.ones(len(positive), dtype=np.int8),
            np.zeros(len(negative), dtype=np.int8),
        ]
        uids = np.asarray([p[0] for p in pairs], dtype=int)
        items = np.asarray([p[1] for p in pairs], dtype=int)
        X = self._features(uids, items)
        permutation = rng.permutation(len(y))
        X = X[permutation]
        y = y[permutation]

        self.model = self.make_estimator()
        self.model.fit(X, y)
        self.fit_seconds = time.perf_counter() - t
        return self

    def _features(self, uids, items):
        uids = np.asarray(uids, dtype=int)
        items = np.asarray(items, dtype=int)
        latent_similarity = np.sum(self.user_emb_norm[uids] * self.item_emb_norm[items], axis=1)
        user_activity = np.log1p(self.user_activity[uids]) / np.log1p(max(float(self.user_activity.max()), 1.0))
        item_popularity = np.log1p(self.item_pop[items]) / np.log1p(max(float(self.item_pop.max()), 1.0))
        user_mean_popularity = np.log1p(self.user_mean_pop[uids]) / np.log1p(max(float(self.item_pop.max()), 1.0))
        popularity_difference = np.abs(item_popularity - user_mean_popularity)
        return np.c_[
            latent_similarity,
            user_activity,
            item_popularity,
            user_mean_popularity,
            popularity_difference,
        ].astype(np.float32)

    def score_items(self, user_id, items):
        if not items:
            return {}
        items = np.asarray(items, dtype=int)
        uids = np.full(len(items), user_id, dtype=int)
        X = self._features(uids, items)
        if hasattr(self.model, "predict_proba"):
            probability = self.model.predict_proba(X)[:, 1]
        else:
            raw = self.model.decision_function(X)
            probability = 1.0 / (1.0 + np.exp(-raw))
        return {int(i): float(v) for i, v in zip(items, probability)}


class NaiveBayesRecommender(PairwiseClassifierRecommender):
    name = "Naive Bayes"

    def make_estimator(self):
        return GaussianNB(var_smoothing=1e-8)


class LogisticRegressionRecommender(PairwiseClassifierRecommender):
    name = "Logistic Regression"

    def make_estimator(self):
        return LogisticRegression(max_iter=350, C=1.0, solver="lbfgs", random_state=self.random_state)


class DecisionTreeRecommender(PairwiseClassifierRecommender):
    name = "Decision Tree"

    def make_estimator(self):
        return DecisionTreeClassifier(
            max_depth=9,
            min_samples_leaf=35,
            random_state=self.random_state,
        )


class RandomForestRecommender(PairwiseClassifierRecommender):
    name = "Random Forest"

    def make_estimator(self):
        return RandomForestClassifier(
            n_estimators=70,
            max_depth=10,
            min_samples_leaf=25,
            n_jobs=-1,
            random_state=self.random_state,
        )


class GradientBoostingRecommender(PairwiseClassifierRecommender):
    name = "Gradient Boosting"

    def __init__(self, latent_dim=32, max_pairs=140_000, random_state=42):
        super().__init__(latent_dim=latent_dim, max_pairs=max_pairs, random_state=random_state)

    def make_estimator(self):
        return HistGradientBoostingClassifier(
            max_iter=90,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=0.4,
            random_state=self.random_state,
        )


MODEL_FACTORIES = {
    "Random": RandomRecommender,
    "Popularity": PopularityRecommender,
    "User-Based CF": UserCFRecommender,
    "Item-Based CF": ItemCFRecommender,
    "SVD": SVDRecommender,
    "K-Means": KMeansRecommender,
    "Naive Bayes": NaiveBayesRecommender,
    "Logistic Regression": LogisticRegressionRecommender,
    "Decision Tree": DecisionTreeRecommender,
    "Random Forest": RandomForestRecommender,
    "Gradient Boosting": GradientBoostingRecommender,
}


def build_all_models(ds, progress_callback=None):
    trained = {}
    for name in MODEL_ORDER:
        model = MODEL_FACTORIES[name]()
        if progress_callback:
            progress_callback(model.name, "training", None)
        model.fit(ds)
        trained[model.name] = model
        if progress_callback:
            progress_callback(model.name, "done", model.fit_seconds)
    return trained
