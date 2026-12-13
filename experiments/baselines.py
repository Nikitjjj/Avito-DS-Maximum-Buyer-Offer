"""Rules, text features, and CPU ranking models."""

from src.launch import run_experiment

BASELINES = (
    "last_price", "max_price", "context_rules", "tfidf",
    "catboost", "blend", "blend_presence", "blend_margin",
)
RANKERS = ("ranker", "ranker_rich", "ranker_query")

EXPERIMENTS = {
    **{
        name: ("run_baselines", "--method", name, "--output", f"artifacts/baselines/{name}")
        for name in BASELINES
    },
    "sparse": ("train_sparse", "--config", "src/configs/sparse.yaml"),
    **{name: ("train_ranker", "--config", f"src/configs/{name}.yaml") for name in RANKERS},
}

if __name__ == "__main__":
    run_experiment(__doc__, EXPERIMENTS)
