"""Per-epoch metrics CSV logger.

Writes <logdir>/metrics.csv with one row per epoch:
    epoch, train_loss, val_CRPS, best_val_CRPS, lr, wall_time_s, timestamp

Why: the upstream repo only stores the final results.yaml and (optionally) aim
runs; the Table-7 review asked for auditable training trajectories
(epoch, train_loss, val_loss/val_CRPS, seed, row, dataset).

The callback is appended AFTER EvaluateCallback so that the validation CRPS of
the current epoch is already in `trainer.callback_metrics`.
"""
import csv
import time
from pathlib import Path

from pytorch_lightning import Callback


class EpochCSVLogger(Callback):
    def __init__(self, logdir, extra=None):
        super().__init__()
        self.path = Path(logdir) / "metrics.csv"
        self.extra = dict(extra or {})
        self._t0 = None
        self._f = None
        self._w = None
        self._best = float("inf")

    def _open(self):
        if self._w is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        cols = ["epoch", "train_loss", "val_CRPS", "best_val_CRPS", "lr", "wall_time_s", "timestamp"]
        cols += list(self.extra)
        self._w.writerow(cols)
        self._f.flush()

    def on_train_start(self, trainer, pl_module):
        self._t0 = time.time()
        self._open()

    def on_train_epoch_end(self, trainer, pl_module):
        if self._w is None:
            return
        cm = trainer.callback_metrics
        train_loss = cm.get("train_loss")
        val_crps = cm.get("val_CRPS")
        train_loss = float(train_loss) if train_loss is not None else ""
        val_crps = float(val_crps) if val_crps is not None else ""
        if val_crps != "" and val_crps < self._best:
            self._best = val_crps
        try:
            lr = pl_module.optimizers().param_groups[0]["lr"]
        except Exception:
            lr = ""
        row = [
            pl_module.current_epoch + 1,
            train_loss,
            val_crps,
            self._best if self._best < float("inf") else "",
            lr,
            round(time.time() - self._t0, 1),
            time.strftime("%Y-%m-%d %H:%M:%S"),
        ]
        row += [self.extra[k] for k in self.extra]
        self._w.writerow(row)
        self._f.flush()

    def on_train_end(self, trainer, pl_module):
        if self._f is not None:
            self._f.close()
            self._f = None