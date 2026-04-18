"""
Local W&B sweep orchestrator for the chrome-diopside training endpoint.

This script runs on a developer machine (e.g. your Mac) and drives a
hyperparameter sweep over the FunctionGemma fine-tuning task. For each
experiment, it:

    1. Asks Weights & Biases for the next hyperparameter combination
    2. POSTs those parameters to the deployed Cerebrium training endpoint
    3. Cerebrium spins up a fresh GPU replica and runs `main.train_model`
    4. Metrics stream to a SEPARATE W&B run created by main.py on Cerebrium

KNOWN LIMITATION: The Bayesian optimizer does not receive training metrics.
The sweep agent creates a local W&B run, fires an async Cerebrium call, and
closes the local run immediately (no metrics). The actual training metrics go
to a separate W&B run on Cerebrium. This means the sweep is effectively
RANDOM SEARCH — the optimizer can't learn from previous results.

To fix this, main.py would need to resume the sweep agent's W&B run instead
of creating a new one. This requires passing the sweep run ID + resume token
to Cerebrium:
    1. The sweep agent creates a run: wandb.init(sweep_id=...) → run.id
    2. Pass run.id + run.resume_token to Cerebrium as params
    3. main.py calls wandb.init(id=run_id, resume="must") instead of
       creating a fresh run
    4. Training metrics attach to the sweep agent's run
    5. Bayesian optimizer sees results and makes informed choices

Until fixed, use this for parallel random search. For Bayesian optimization,
run the sweep synchronously (remove ?async=true) — slower but the optimizer
sees each result before picking the next config.

Usage:
    bun run sweep
"""

import os
from typing import Any

import requests

import wandb

CEREBRIUM_API_KEY = os.getenv("CEREBRIUM_API_KEY")

# Base URL of the deployed Cerebrium app. The train_model endpoint and
# ?async=true are appended below.
ENDPOINT_BASE = os.getenv(
    "CEREBRIUM_ENDPOINT_URL",
    "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train",
).rstrip("/")
ENDPOINT_URL = f"{ENDPOINT_BASE}/train_model?async=true"

WANDB_PROJECT = "chrome-diopside"


def train_with_params(params: dict[str, Any]) -> dict[str, Any]:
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
            params.update(
                {
                    "wandb_project": WANDB_PROJECT,
                    "base_model": "unsloth/functiongemma-270m-it",
                    "run_name": f"sweep-{run.id}",
                    "num_distractors": 3,
                    "test_size": 0.2,
                    "seed": 3407,
                }
            )

            try:
                result = train_with_params(params)
                print(f"Triggered run: {result}")
            except Exception as e:
                print(f"Failed to trigger run: {e}")
                run.finish(exit_code=1)

    # Number of experiments to run. Each one trains for ~30-60 minutes
    # depending on the chosen epoch count and dataset size. With
    # max_replicas=5 in cerebrium.toml, up to 5 run in parallel.
    # Start with a small count to verify the sweep works end-to-end.
    wandb.agent(sweep_id, function=sweep_iteration, count=5)


if __name__ == "__main__":
    main()
