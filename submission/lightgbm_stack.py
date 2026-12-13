"""Refit the saved LightGBM configurations and export the fold ensemble."""
from pathlib import Path

from submission.common import (
    ROOT, evaluate_fold, export_folds, load_artifact, load_evaluation_data, parser_for, read_json,
)


def main():
    parser = parser_for(__doc__, ROOT / "artifacts/ruroberta_long")
    parser.add_argument("--peers", type=Path, help="Directory containing the ruBERT and XLM-R artifacts")
    args = parser.parse_args()
    peers = args.peers or args.source.parent

    import numpy as np
    from src.candidate_stacking import tree_predict

    val, test = load_evaluation_data()
    directory = args.source / "l2_lgbm"
    cutoffs = read_json(directory / "metrics.json")["nested_thresholds"]
    dataset = load_artifact(args.source / "dataset.pkl")
    predictions, test_pools = {}, []
    val_by_key = {c.key: c for c in val}
    features = None
    for fold in range(5):
        job = read_json(directory / f"fold_{fold}/job.json")
        params = read_json(directory / f"fold_{fold}/tuning.json")
        saved_path = Path(job["matrices"])
        matrix_file = args.source / saved_path.parent.name / saved_path.name
        if matrix_file.is_file():
            fit, held, test_matrix, _, _ = load_artifact(matrix_file)
        else:
            from src.candidate_features import feature_map
            from src.jobs.rebuild_window_features import rebuild

            if features is None:
                print("Rebuilding features from saved fold predictions", flush=True)
                features = feature_map(dataset.chats + dataset.test, workers=2)
            fit, held, test_matrix = rebuild(dataset, fold, features, args.source, peers)
        indices = [i for i, chat in enumerate(held.chats) if chat.key in val_by_key]
        held = held.take(np.array(indices, dtype=int))
        if any(c != val_by_key[c.key] for c in held.chats) or list(test_matrix.chats) != test:
            raise ValueError("Input CSV differs from saved features")
        held_pools, test_pool = tree_predict("l2_lgbm", fit, [held, test_matrix], params,
                                           job["settings"], np.zeros(2))
        evaluate_fold(held.chats, held_pools, cutoffs[str(fold)], predictions)
        test_pools.append(test_pool)
        print(f"Fold {fold} completed", flush=True)

    export_folds(args.output, val, test, predictions, test_pools, list(cutoffs.values()))


if __name__ == "__main__":
    main()
