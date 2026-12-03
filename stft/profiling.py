"""Optional rank-zero Nsight capture and NVTX annotations."""

from contextlib import contextmanager, nullcontext

import torch

from stft.model import StFT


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
        self._module_ranges = []

    def attach_model(self, model):
        """Add forward and backward ranges for each StFT level's modules.

        Labels are ``fwd/L{level}/{name}`` and ``bwd/L{level}/{name}`` for
        patchify, block, spectral, spatial, and unpatchify. Other model types
        get no module ranges. Hooks are removed when the capture closes.
        """
        if not self.enabled or self.finished or not isinstance(model, StFT):
            return
        for level, block in enumerate(model.blocks):
            # Paths before their block: a block's backward ends on the same
            # parameter-gradient hook as its last path, and hooks run in
            # registration order.
            for name, module in (
                ("patchify", model.patchify[level]),
                ("spectral", block.spectral),
                ("spatial", block.spatial),
                ("block", block),
                ("unpatchify", model.unpatchify[level]),
            ):
                self._module_ranges.append(_ModuleRanges(self, module, f"L{level}/{name}"))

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
            for module_ranges in self._module_ranges:
                module_ranges.remove()
            self._module_ranges = []
            try:
                torch.cuda.synchronize(self.device)
            finally:
                torch.cuda.profiler.stop()


def _grad_tensors(values):
    if isinstance(values, torch.Tensor):
        values = (values,)
    elif not isinstance(values, (tuple, list)):
        return []
    return [v for v in values if isinstance(v, torch.Tensor) and v.requires_grad]


class _ModuleRanges:
    """NVTX start/end ranges around one module's forward and backward.

    Backward kernels are launched by the autograd thread, so the backward range
    is opened and closed by autograd-graph hooks that run on that thread:
    it starts just before the first backward node for the module's output runs,
    and ends once every trainable parameter of the module has accumulated its
    gradient and every grad-requiring input has received its gradient. Start/end
    ranges (rather than push/pop) keep this independent of hook ordering, and
    Nsight projects them onto the GPU when they start and end on one thread.
    """

    def __init__(self, profiler, module, label):
        self.profiler = profiler
        self.label = label
        self.num_params = sum(1 for p in module.parameters() if p.requires_grad)
        self.fwd_id = None
        self.bwd_id = None
        self.pending = 0
        self.inputs = []
        self.handles = [
            module.register_forward_pre_hook(self._forward_pre),
            module.register_forward_hook(self._forward_post),
        ]
        self.handles += [
            p.register_post_accumulate_grad_hook(self._param_done)
            for p in module.parameters()
            if p.requires_grad
        ]

    def _forward_pre(self, module, args):
        if not self.profiler.active:
            return
        # A previous backward that never completed (e.g. an unused parameter).
        self._end_backward()
        self.pending = 0
        # Leaf inputs are skipped: hooks registered on them would persist.
        self.inputs = (
            [t for t in _grad_tensors(args) if t.grad_fn is not None]
            if torch.is_grad_enabled()
            else []
        )
        self.fwd_id = torch.cuda.nvtx.range_start(f"fwd/{self.label}")

    def _forward_post(self, module, args, output):
        if self.fwd_id is None:
            return
        torch.cuda.nvtx.range_end(self.fwd_id)
        self.fwd_id = None
        outputs = [t for t in _grad_tensors(output) if t.grad_fn is not None]
        pending = self.num_params + len(self.inputs)
        if not torch.is_grad_enabled() or not outputs or pending == 0:
            self.inputs = []
            return
        self.pending = pending
        for grad_fn in {t.grad_fn for t in outputs}:
            grad_fn.register_prehook(self._backward_start)
        for t in self.inputs:
            t.register_hook(self._input_done)
        self.inputs = []

    def _backward_start(self, grad_outputs):
        if self.profiler.active and self.bwd_id is None and self.pending:
            self.bwd_id = torch.cuda.nvtx.range_start(f"bwd/{self.label}")

    def _input_done(self, grad):
        self._count_done()

    def _param_done(self, param):
        self._count_done()

    def _count_done(self):
        if self.pending:
            self.pending -= 1
            if not self.pending:
                self._end_backward()

    def _end_backward(self):
        if self.bwd_id is not None:
            torch.cuda.nvtx.range_end(self.bwd_id)
            self.bwd_id = None

    def remove(self):
        for range_id in (self.fwd_id, self.bwd_id):
            if range_id is not None:
                torch.cuda.nvtx.range_end(range_id)
        self.fwd_id = self.bwd_id = None
        self.pending = 0
        for handle in self.handles:
            handle.remove()
        self.handles = []
