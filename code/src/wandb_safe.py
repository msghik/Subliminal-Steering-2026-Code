"""Start the W&B run before training, so that a W&B outage cannot stop an experiment.

wandb.init() raises when the server is down (HTTP 500, 2026-12-17), and the Hugging Face callback calls it inside
trainer.train(). Starting the run first makes the callback reuse it. Logging only: training is not affected.
"""
import os


def start_wandb(run_name, wandb=None):
    """Returns "online", "offline" (files stay in ./wandb; upload later with `wandb sync`) or "none"."""
    try:
        if wandb is None:
            import wandb
        if wandb.run is not None:
            return "online"
        kw = dict(project=os.environ.get("WANDB_PROJECT", "huggingface"), name=run_name)
    except Exception as e:
        print(f"WARNING: W&B unavailable ({type(e).__name__}); training without it")
        return "none"
    try:
        wandb.init(**kw)
        return "online"
    except Exception as e:
        print(f"WARNING: W&B server unreachable ({type(e).__name__}); logging offline")
    try:
        wandb.init(mode="offline", **kw)
        return "offline"
    except Exception as e:
        print(f"WARNING: W&B offline mode failed too ({type(e).__name__}); training without it")
        return "none"
