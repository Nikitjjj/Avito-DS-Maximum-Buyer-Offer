from src.models.ranker import Ranker
from src.training import train_cli


if __name__ == "__main__":
    train_cli(Ranker, "src/configs/ranker.yaml")
