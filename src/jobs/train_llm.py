from src.models.llm_qlora import LLM
from src.training import train_cli


if __name__ == "__main__":
    train_cli(LLM, "src/configs/qwen3.yaml", gpu=True)
