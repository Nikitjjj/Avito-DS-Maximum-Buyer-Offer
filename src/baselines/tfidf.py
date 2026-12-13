from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression

from src.baselines.candidates import candidates, context


def classifier():
    return make_pipeline(
        FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000)),
            ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=100000)),
        ]),
        LogisticRegression(C=2, max_iter=300, random_state=42),
    )


class TfidfRanker:
    def fit(self, chats):
        texts, labels = [], []
        for chat in chats:
            for index, span in candidates(chat):
                texts.append(context(chat, index, span))
                labels.append(span.text == chat.target)
        self.model = classifier().fit(texts, labels)
        return self

    def predict(self, chats):
        pools = []
        for chat in chats:
            items = candidates(chat)
            pool = {}
            if items:
                probabilities = self.model.predict_proba([context(chat, i, s) for i, s in items])[:, 1]
                for (_, span), probability in zip(items, probabilities):
                    pool[span.text] = max(pool.get(span.text, 0), float(probability))
            pools.append(pool)
        return pools
