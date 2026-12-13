"""Language model training, candidate scoring, and the final stack."""

from src.launch import run_experiment

EXPERIMENTS = {
    "qwen06": ("train_llm", "--config", "src/configs/qwen06.yaml"),
    "qwen3b": ("train_qwen3b_lora",),
    "bge": ("llm_ensemble.bge",),
    "qwen7b": ("llm_ensemble.llm", "--model", "qwen"),
    "tlite": ("llm_ensemble.llm", "--model", "tlite"),
    "qwen_candidate_scores": ("llm_ensemble.llm", "--model", "qwen", "--mode", "score"),
    "stack_qwen": ("llm_ensemble.stack", "--models", "qwen"),
    "stack_tlite": ("llm_ensemble.stack", "--models", "tlite"),
    "stack_full": ("llm_ensemble.stack", "--models", "qwen,tlite"),
    "llm_ensemble": ("llm_ensemble.run",),
}

if __name__ == "__main__":
    run_experiment(__doc__, EXPERIMENTS)
