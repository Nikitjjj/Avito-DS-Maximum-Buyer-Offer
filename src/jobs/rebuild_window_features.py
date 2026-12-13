"""Rebuild temporary matrices from saved fold predictions."""
from src.contracts import read_stage_rows
from src.candidate_stacking import candidate_matrix
from src.clean_features import pragmatic_flags


def rebuild(dataset, fold, features, source, peers):
    scenarios = {case.name: case for case in dataset.scenarios}
    fit = [i for _, group in dataset.inner[fold] for i in group]
    held = dataset.outer(fold)

    def pools(name, scenario, selected, test=False):
        directory = source if name == "ruroberta_long" else peers / name
        case = scenarios[scenario]
        rows = dataset.test if test else [dataset.chats[i] for i in case.held]
        folds = [-1] * len(rows) if test else [dataset.folds[i] for i in case.held]
        values = read_stage_rows(directory / scenario / ("test.jsonl" if test else "held.jsonl"), rows, folds)
        if test:
            return values
        lookup = dict(zip(case.held, values, strict=True))
        return [lookup[i] for i in selected]

    views = []
    for name in ("ruroberta_long", "xlm_roberta", "rubert"):
        views.append((
            [p for scenario, group in dataset.inner[fold] for p in pools(name, scenario, group)],
            pools(name, f"fold_{fold}", held),
            pools(name, f"fold_{fold}", [], test=True),
        ))
    partitions = ([dataset.chats[i] for i in fit], [dataset.chats[i] for i in held], dataset.test)
    return tuple(candidate_matrix(chats, features, [v[i] for v in views], None,
                                  extra_features=pragmatic_flags)
                 for i, chats in enumerate(partitions))
