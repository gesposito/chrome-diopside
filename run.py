"""
Local W&B sweep orchestrator for the chrome-diopside training endpoint.

This script runs on a developer machine (e.g. your Mac) and drives a Bayesian
hyperparameter sweep over the FunctionGemma fine-tuning task. For each
experiment, it:

    1. Asks Weights & Biases for the next hyperparameter combination
    2. POSTs those parameters to the deployed Cerebrium training endpoint
    3. Cerebrium spins up a fresh GPU replica and runs `main.train_model`
    4. Metrics stream back to the W&B run as training progresses
    5. The trained LoRA adapter is uploaded to a HuggingFace Hub repo

Calls are made asynchronously: each POST returns a `run_id` immediately
without waiting for training to finish, so the sweep agent can fan out
multiple experiments in parallel up to Cerebrium's concurrency limit.

Usage:
    export CEREBRIUM_API_KEY=...
    export WANDB_API_KEY=...
    python run.py
"""

import os
from typing import Any, Dict

import requests
import wandb


CEREBRIUM_API_KEY = os.getenv("CEREBRIUM_API_KEY")

# URL of the deployed Cerebrium endpoint. The `?async=true` query parameter
# is critical: without it, the gateway times out the connection after a few
# minutes and Cerebrium kills the container mid-training.
ENDPOINT_URL = os.getenv(
    "CEREBRIUM_ENDPOINT_URL",
    "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train/train_model?async=true",
)

WANDB_PROJECT = "chrome-diopside"


def train_with_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Trigger one training run on Cerebrium with the given hyperparameters.

    Returns the gateway's response (a dict containing the assigned `run_id`).
    Raises if the gateway returns anything other than 202 Accepted.
    """
    response = requests.post(
        ENDPOINT_URL,
        json={"params": params},
        headers={
            "Authorization": f"Bearer {CEREBRIUM_API_KEY}",
            "Content-Type": "application/json",
        },
    )
    if response.status_code != 202:
        raise Exception(f"Training failed: {response.text}")
    return response.json()


# Bayesian sweep configuration. W&B uses a Gaussian process under the hood
# to focus on promising regions of the search space rather than blindly
# enumerating every combination. This is much cheaper than grid search for
# the same final quality.
#
# Note: ranges are tuned for an L4/A10 (24 GB GPU) running on the cleaned
# CDP dataset. Larger batch sizes will OOM at our sequence lengths.
sweep_config = {
    "method": "bayes",
    "metric": {"name": "eval/loss", "goal": "minimize"},
    "parameters": {
        "learning_rate": {
            "distribution": "log_uniform_values",
            "min": 1e-5,
            "max": 5e-4,
        },
        "num_train_epochs": {"values": [2, 3, 5, 8]},
        "batch_size": {"values": [1, 2]},
        "gradient_accumulation_steps": {"values": [4, 8, 16]},
        "lora_r": {"values": [16, 32, 64]},
        "lora_alpha": {"values": [32, 64, 128]},
        "warmup_steps": {"values": [0, 10, 25]},
        "lr_scheduler_type": {"values": ["constant", "linear", "cosine"]},
    },
}


def main():
    """Initialise the sweep and launch a fixed number of experiments."""
    sweep_id = wandb.sweep(sweep_config, project=WANDB_PROJECT)

    def sweep_iteration():
        """Single sweep step: pick params, fire the Cerebrium endpoint."""
        with wandb.init() as run:
            params = wandb.config.as_dict()

            # Inject fixed values that aren't being swept over.
            # hub_repo is deliberately omitted: each sweep run saves its LoRA
            # to /persistent-storage/ only. After the sweep, pick the winner
            # from the W&B dashboard and push it with the push_lora endpoint.
            params.update({
                "wandb_project": WANDB_PROJECT,
                "base_model": "unsloth/functiongemma-270m-it",
                "run_name": f"sweep-{run.id}",
                "test_size": 0.2,
                "seed": 3407,
            })

            try:
                result = train_with_params(params)
                print(f"Triggered run: {result}")
            except Exception as e:
                print(f"Failed to trigger run: {e}")
                run.finish(exit_code=1)

    # Number of experiments to run. Each one trains for ~15-60 minutes
    # depending on the chosen epoch count and dataset size, so 10 runs
    # spread across 3 parallel replicas takes a few hours wall-clock.
    wandb.agent(sweep_id, function=sweep_iteration, count=10)


if __name__ == "__main__":
    main()
