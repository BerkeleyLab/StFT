"""Optional rank-zero Nsight capture and NVTX annotations."""

from contextlib import contextmanager, nullcontext

import torch


class TrainingProfiler:
    """Capture one window of DataLoader batches, counted from process startup.

    Counters deliberately do not belong to checkpoints. A window spanning an
    epoch boundary also captures intervening validation and checkpoint work.
    """

    def __init__(self, config=None, *, device=None, rank=0):
        config = config or {}
        self.warmup_batches = config.get("warmup_batches", 10)
        self.capture_batches = config.get("capture_batches", 5)
        for name, minimum in (("warmup_batches", 0), ("capture_batches", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"profiling.{name} must be an integer >= {minimum}")
        enabled = config.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("profiling.enabled must be a boolean")
        self.stop_after_capture = config.get("stop_after_capture", False)
        if type(self.stop_after_capture) is not bool:
            raise ValueError("profiling.stop_after_capture must be a boolean")
        self.device = device
        self.enabled = enabled and device is not None and device.type == "cuda" and rank == 0
        self.batches = 0
        self.active = False
        self.finished = False
        self.stop_requested = False

    def range(self, name):
        return torch.cuda.nvtx.range(name) if self.active else nullcontext()

    @contextmanager
    def batch(self):
        """Enter before next(loader); exit before the batch's stop check."""
        if self.enabled and not self.finished and self.batches == self.warmup_batches:
            torch.cuda.synchronize(self.device)
            torch.cuda.profiler.start()
            self.active = True
        try:
            with self.range("train/batch"):
                yield
        except BaseException:
            self.close()
            raise
        else:
            self.batches += 1
            if self.active and self.batches >= self.warmup_batches + self.capture_batches:
                self.close()
                self.stop_requested = self.stop_after_capture

    def close(self):
        """Drain captured GPU work and stop once, including on early exit."""
        if self.active:
            self.active = False
            self.finished = True
            try:
                torch.cuda.synchronize(self.device)
            finally:
                torch.cuda.profiler.stop()
