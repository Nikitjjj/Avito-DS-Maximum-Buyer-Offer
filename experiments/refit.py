"""Rebuild the historical refit CSV. LLMs saw val, so no holdout score is reported."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression

from submission.extended_stack import features
from src.data import text_folds
from src.jobs.llm_ensemble import stack
from src.postprocess import choose
from src.validation import write_submission


def rebuild(data_dir, root, dest):
    source = root / 'refit_ensemble'
    lexical = joblib.load(source / 'lexical.joblib')
    chats, X, y, owners, spans = features('val', data_dir, root, source, lexical, False)
    # Cross-fit the meta-classifier only. This does not undo LLM exposure to val.
    oof = np.empty(len(y))
    for train, held in text_folds(chats, 42, 5):
        a = np.flatnonzero(np.isin(owners, train))
        b = np.flatnonzero(np.isin(owners, held))
        oof[b] = stack.fit_predict(X, y, a, b)
    iso = IsotonicRegression(out_of_bounds='clip').fit(oof, y)
    pools = stack.to_pools(range(len(chats)), owners, spans, iso.predict(oof))
    thresholds = stack.decision_thresholds(chats, pools, 'anchor')
    model = stack.fit_models(X, y)
    test, Z, _, owners, spans = features('test', data_dir, root, source, lexical, False)
    probs = iso.predict(stack.predict_models(model, Z))
    pools = stack.to_pools(range(len(test)), owners, spans, probs)
    answers = [choose(c, p, thresholds) for c, p in zip(test, pools, strict=True)]
    write_submission(dest, test, answers, exact_buyer=True)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('artifacts'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/refit/answer.csv'))
    args = parser.parse_args()
    print(rebuild(args.data, args.source, args.output))
