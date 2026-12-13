from src.models.sparse import SparseRanker
from src.training import train_cli


if __name__ == "__main__":
    train_cli(SparseRanker, "src/configs/sparse.yaml")
