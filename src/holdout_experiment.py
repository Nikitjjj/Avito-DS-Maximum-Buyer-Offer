"""Train/val separation and inexpensive validation of candidate pools."""
from pathlib import Path

from src.data import NONE, VERTICALS, load_split, text_folds
from src.metrics import scores
from src.postprocess import choose, thresholds


def exclude_overlap(train, val):
    """Keep validation texts out of training, even under another chat_id."""
    fingerprints = {chat.fingerprint for chat in val}
    return [chat for chat in train if chat.fingerprint not in fingerprints]


def load_holdout(data: Path):
    train, val = load_split(data, 'train'), load_split(data, 'val')
    clean = exclude_overlap(train, val)
    print(f'Train: {len(clean)}; val: {len(val)}; excluded duplicates: {len(train)-len(clean)}', flush=True)
    return clean, val


def mix_pools(left, right, weight):
    return [
        {span: (1-weight)*a.get(span, 0.) + weight*b.get(span, 0.)
         for span in set(a) | set(b)}
        for a, b in zip(left, right, strict=True)
    ]


def evaluate(chats, variants, splits=None):
    """Select blend and thresholds on calibration rows only, then score held rows.

    This cross-fits the decision rule, not the neural networks. Repeated model
    selection using this report still makes val an exploratory benchmark.
    """
    splits = splits if splits is not None else text_folds(chats, seed=42, count=5)
    target = [c.target for c in chats]
    vertical = [c.vertical for c in chats]
    fixed = {}
    for name, pools in variants.items():
        pred = [choose(c, p, dict.fromkeys(VERTICALS, .5)) for c, p in zip(chats, pools, strict=True)]
        fixed[name] = scores(target, pred, vertical)
    predictions = [None] * len(chats)
    decisions = []
    for calibration, held in splits:
        if set(calibration) & set(held):
            raise ValueError('calibration and evaluation overlap')
        cal_chats = [chats[i] for i in calibration]
        choices = []
        for name, pools in variants.items():
            cal_pools = [pools[i] for i in calibration]
            cutoffs = thresholds(cal_chats, cal_pools)
            pred = [choose(c, p, cutoffs) for c, p in zip(cal_chats, cal_pools)]
            score = scores([c.target for c in cal_chats], pred, [c.vertical for c in cal_chats])['Macro-F1']
            choices.append((score, name, cutoffs))
        _, name, cutoffs = max(choices, key=lambda x: (x[0], x[1]))
        decisions.append({'variant': name, 'thresholds': cutoffs})
        for i in held:
            if predictions[i] is not None:
                raise ValueError('repeated evaluation row')
            predictions[i] = choose(chats[i], variants[name][i], cutoffs)
    if any(p is None for p in predictions):
        raise ValueError('missing evaluation rows')
    return {
        'fixed_threshold_0.5': fixed,
        'crossfit_selection': scores(target, predictions, vertical),
        'decisions': decisions,
        'note': 'Neural models train on train only. Blend/threshold selection is cross-fitted within val. Repeated experiment selection on val remains exploratory.',
    }
