from src.models.encoder_qa import Encoder
from src.training import train_cli


if __name__ == "__main__":
    train_cli(Encoder, "src/configs/mdeberta.yaml", gpu=True)
