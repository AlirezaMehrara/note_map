"""Group documents by their embeddings."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score

PERSIAN_STOP = "و در به از که این را با است برای آن یک تا می ها های شود شده"
STOP = list(ENGLISH_STOP_WORDS) + PERSIAN_STOP.split()


# returns (category index, score) for each file, index is -1 when unsure
def classify(vectors, label_vectors, min_confidence):
    results = []
    for vec in vectors:
        sims = label_vectors @ vec * 50  # 50 spreads out close similarities

        # softmax
        probs = np.exp(sims - sims.max())
        probs = probs / probs.sum()

        best = int(probs.argmax())
        score = float(probs[best])
        if score < min_confidence:
            best = -1
        results.append((best, score))
    return results


def cluster(vectors, k=0):
    n = len(vectors)
    if n < 3:
        return [0] * n

    if k:
        model = KMeans(min(k, n), n_init=10, random_state=0)
        return model.fit_predict(vectors).tolist()

    # no k given: try a few and keep the best silhouette score
    best_labels = [0] * n
    best_score = -2
    for size in range(2, min(8, n - 1) + 1):
        labels = KMeans(size, n_init=10, random_state=0).fit_predict(vectors)
        if not 1 < len(set(labels)) < n:
            continue
        score = silhouette_score(vectors, labels)
        if score > best_score:
            best_score = score
            best_labels = labels.tolist()
    return best_labels


# name each cluster with its 3 most typical words
def name_clusters(texts, labels):
    ids = sorted(set(labels))

    # one big text per cluster
    joined = []
    for i in ids:
        docs = [text for text, label in zip(texts, labels) if label == i]
        joined.append(" ".join(docs))

    tfidf = TfidfVectorizer(stop_words=STOP, max_features=5000)
    try:
        matrix = tfidf.fit_transform(joined).toarray()
    except ValueError:  # no usable words
        return {i: f"Topic {i + 1}" for i in ids}

    words = tfidf.get_feature_names_out()
    names = {}
    for i, row in zip(ids, matrix):
        top = row.argsort()[::-1][:3]
        name = ", ".join(words[j] for j in top if row[j])
        names[i] = name or f"Topic {i + 1}"
    return names