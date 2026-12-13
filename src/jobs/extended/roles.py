"""Train-only presence features with separate vocabularies for the two speakers."""
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.amounts import MASK, WIDE_NUMBER
from src.data import NONE, VERTICALS


def normalize(text):
    text = MASK.sub(" ", text.lower().replace('ё', 'е'))
    def replace(match):
        n = len(re.sub(r'\D', '', match.group()))
        return f" число{min(7, n)} "
    return ' '.join(WIDE_NUMBER.sub(replace, text).split())


def views(chat):
    messages = [(m.seller, normalize(m.text)) for m in chat.messages]
    buyer = ' конец '.join(t for seller, t in messages if not seller)
    seller = ' конец '.join(t for seller, t in messages if seller)
    windows, replies = [], []
    for i, (is_seller, text) in enumerate(messages):
        if is_seller:
            continue
        for match in re.finditer(r'число\d', text):
            windows.append(' слева ' + text[max(0, match.start()-44):match.start()]
                           + ' сумма ' + text[match.end():match.end()+44] + ' справа ')
        if 'число' in text:
            replies.append(next((t for role, t in messages[i+1:] if role and t), 'без ответа')[:120])
    return buyer, seller, ' '.join(windows), ' '.join(replies)


def role_scores(train, chats):
    """Fit a binary model for each vertical using no val or test labels."""
    result = np.full(len(chats), np.nan)
    for vertical in VERTICALS:
        fit = [c for c in train if c.vertical == vertical]
        ids = [i for i, c in enumerate(chats) if c.vertical == vertical]
        train_texts = [views(c) for c in fit]
        eval_texts = [views(chats[i]) for i in ids]
        X, Z = [], []
        for j in range(4):
            for mode, sizes in [('word', (1, 2)), ('char', (3, 4))]:
                vec = TfidfVectorizer(analyzer=mode, ngram_range=sizes, min_df=3,
                                      max_features=30000, sublinear_tf=True, dtype=np.float32)
                X.append(vec.fit_transform([t[j] for t in train_texts]))
                Z.append(vec.transform([t[j] for t in eval_texts]))
        model = LogisticRegression(C=3, solver='liblinear', max_iter=200, random_state=42)
        model.fit(hstack(X, format='csr'), [c.target != NONE for c in fit])
        result[ids] = model.decision_function(hstack(Z, format='csr'))
    if not np.all(np.isfinite(result)):
        raise ValueError("Missing presence predictions")
    return result
