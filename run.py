"""
Local W&B sweep orchestrator.

Runs locally on your Mac. For each sweep iteration, calls the Cerebrium
training endpoint async with the chosen hyperparameters.
"""

import os
import requests
from typing import Any, Dict

import wandb


CEREBRIUM_API_KEY = os.getenv("CEREBRIUM_API_KEY")
ENDPOINT_URL = os.getenv(
    "CEREBRIUM_ENDPOINT_URL",
    "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxx/chrome-diopside-train/train_model?async=true",
)
WANDB_PROJECT = "chrome-diopside"


def train_with_params(params: Dict[str, Any]):
    """Send training params to the Cerebrium endpoint."""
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


# Bayesian sweep over the most impactful hyperparameters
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
        "batch_size": {"values": [2, 4, 8]},
        "gradient_accumulation_steps": {"values": [1, 2, 4]},
        "lora_r": {"values": [16, 32, 64, 128]},
        "lora_alpha": {"values": [32, 64, 128, 256]},
        "warmup_steps": {"values": [0, 10, 25, 50]},
        "lr_scheduler_type": {"values": ["constant", "linear", "cosine"]},
    },
}


def main():
    sweep_id = wandb.sweep(sweep_config, project=WANDB_PROJECT)

    def sweep_iteration():
        with wandb.init() as run:
            params = wandb.config.as_dict()
            params.update({
                "wandb_project": WANDB_PROJECT,
                "base_model": "unsloth/functiongemma-270m-it",
                "run_name": f"sweep-{run.id}",
                "test_size": 0.2,
                "seed": 3407,
            })

            try:
                result = train_with_params(params)
                print(f"Triggered: {result}")
            except Exception as e:
                print(f"Failed: {e}")
                run.finish(exit_code=1)

    # Run N experiments
    wandb.agent(sweep_id, function=sweep_iteration, count=10)


if __name__ == "__main__":
    main()
