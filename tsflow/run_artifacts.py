"""Per-run artefact callback for the Table-7 v2 protocol.

Writes, inside the run directory:

    config.yaml            (copied by train_model.py)
    metadata.json          git commit, versions, dataset, seed, row, gpu
    metrics.jsonl          one JSON object per epoch (flush after every line)
    checkpoints/best.ckpt  validation-selected weights (used for final test)
    checkpoints/last.ckpt  last epoch weights (for resuming)
    train.log              stdout/stderr (writer: the runner script)

metrics.jsonl row:
    {"epoch": int, "global_step": int, "train_loss": float,
     "val_loss": null, "val_CRPS": float|null, "lr": float,
     "seed": int, "wall_time_s": float, "timestamp": str}

Notes
-----
* `val_loss` is always null: this code base has no validation dataloader, the
  validation loop only computes forecasting CRPS every `eval_every` epochs.
* `val_CRPS` is only present on epochs where validation actually ran; the other
  epochs carry null.  Nothing is interpolated.
* Test CRPS is evaluated once, after the best checkpoint has been loaded.
"""
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
from pytorch_lightning import Callback


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parents[1]), text=True
        ).strip()
    except Exception:
        return "unknown"


class RunArtifacts(Callback):
    def __init__(self, run_dir, dataset, row, seed, eval_every):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.meta = {
            "dataset": dataset,
            "row": row,
            "seed": seed,
            "eval_every": eval_every,
            "git_commit": _git_commit(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._f = None
        self._t0 = None
        self._gn = []

    def on_train_start(self, trainer, pl_module):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "metadata.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))
        self._f = open(self.run_dir / "metrics.jsonl", "w")
        self._t0 = time.time()

    def on_after_backward(self, trainer, pl_module):
        # total gradient L2 norm of this batch (pre-clipping)
        total = 0.0
        for p in pl_module.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().norm(2)) ** 2
        self._gn.append(math.sqrt(total))

    def on_train_epoch_end(self, trainer, pl_module):
        if self._f is None:
            return
        cm = trainer.callback_metrics
        epoch = pl_module.current_epoch + 1
        train_loss = cm.get("train_loss")
        val_crps = cm.get("val_CRPS") if epoch % self.meta["eval_every"] == 0 else None
        try:
            lr = float(pl_module.optimizers().param_groups[0]["lr"])
        except Exception:
            lr = None
        row = {
            "epoch": epoch,
            "global_step": int(trainer.global_step),
            "train_loss": float(train_loss) if train_loss is not None else None,
            "val_loss": None,
            "val_CRPS": float(val_crps) if val_crps is not None else None,
            "lr": lr,
            "seed": self.meta["seed"],
            "grad_norm_mean": (sum(self._gn) / len(self._gn)) if self._gn else None,
            "grad_norm_max": max(self._gn) if self._gn else None,
            "wall_time_s": round(time.time() - self._t0, 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._gn = []
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()

    def on_train_end(self, trainer, pl_module):
        if self._f is not None:
            self._f.close()
            self._f = None