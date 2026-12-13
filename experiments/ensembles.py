"""Encoder stacks, price presence, and ensembles of candidate strings."""

from src.launch import run_experiment

EXPERIMENTS = {
    "encoder_stack": ("run_nested_stacking",),
    "window_stack": ("run_ruroberta_clean_stack",),
    "cpu_presence": ("train_cpu_presence",),
    "symbolic_stack": ("train_symbolic_stack",),
    "string_ensemble": ("build_string_ensemble",),
    "holdout_comparison": ("run_holdout_comparison",),
}

if __name__ == "__main__":
    run_experiment(__doc__, EXPERIMENTS)
