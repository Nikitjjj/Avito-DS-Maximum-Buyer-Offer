"""Span extraction, context verification, and candidate reranking."""

from src.launch import run_experiment

ENCODERS = ("mdeberta", "mdeberta_aligned", "rubert_tiny2", "ruroberta", "ruroberta_fast")

EXPERIMENTS = {
    **{name: ("train_encoder", "--config", f"src/configs/{name}.yaml") for name in ENCODERS},
    "ruroberta_cv": ("train_encoder", "--config", "src/configs/ruroberta_cv.yaml", "--mode", "cv"),
    "ruroberta_windows": ("run_ruroberta_clean_stack", "--encoder-only"),
    "window_errors": ("audit_window_predictions",),
    "neural_verifier": ("train_neural_verifier",),
    "rumodernbert": ("train_rumodernbert", "--mode", "full"),
    "span_reranker": ("train_span_reranker",),
    "buyer_rubert": ("train_buyer_qa", "--preset", "rubert_buyer_qa"),
    "buyer_deberta": ("train_buyer_qa", "--preset", "deberta_buyer_qa"),
    "buyer_xlmr": ("train_buyer_qa", "--preset", "xlmr_buyer_qa"),
}

if __name__ == "__main__":
    run_experiment(__doc__, EXPERIMENTS)
