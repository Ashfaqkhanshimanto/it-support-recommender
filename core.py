"""Course-baseline content recommender: CountVectorizer + cosine similarity."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_guides(path=None):
    if path is None:
        path = Path(__file__).parent / "data" / "guides.json"
    guides = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [g["id"] for g in guides]
    if not guides or len(ids) != len(set(ids)):
        raise ValueError("Guide data must be nonempty and have unique IDs")
    if any(not g["title"].strip() or not g["steps"] for g in guides):
        raise ValueError("Each guide needs a title and steps")
    return guides


def guide_text(guide):
    return f"{guide['title']} {guide['symptoms']} {guide.get('keywords', '')}"


class CountRecommender:
    def __init__(self, guides):
        self.guides = guides
        self.vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([guide_text(g) for g in guides])

    def search(self, question, top_k=3):
        if not question or not question.strip():
            return []
        query_vec = self.vectorizer.transform([question])
        if query_vec.nnz == 0:
            return []
        scores = cosine_similarity(query_vec, self.matrix)[0]
        indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        return [{**self.guides[i], "score": round(float(scores[i]), 4)}
                for i in indices[:top_k] if scores[i] > 0]


def hit_at_k(ranked, expected_id, k):
    return int(any(g["id"] == expected_id for g in ranked[:k]))
