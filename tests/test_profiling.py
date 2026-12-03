from contextlib import contextmanager
from unittest.mock import Mock

import pytest
import torch

from stft.config import validate_resume_config
from stft.profiling import TrainingProfiler


@pytest.fixture
def events(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: calls.append("start"))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: calls.append("stop"))

    @contextmanager
    def nvtx_range(name):
        calls.append(("enter", name))
        try:
            yield
        finally:
            calls.append(("exit", name))

    monkeypatch.setattr(torch.cuda.nvtx, "range", nvtx_range)

    names = {}

    def range_start(name):
        range_id = len(names)
        names[range_id] = name
        calls.append(("start", name))
        return range_id

    monkeypatch.setattr(torch.cuda.nvtx, "range_start", range_start)
    monkeypatch.setattr(
        torch.cuda.nvtx, "range_end", lambda range_id: calls.append(("end", names[range_id]))
    )
    return calls


def profiler(**kwargs):
    return TrainingProfiler(
        {"enabled": True, "warmup_batches": 1, "capture_batches": 2, **kwargs},
        device=torch.device("cuda:0"),
    )


@pytest.mark.parametrize("enabled,device,rank", [
    (False, "cuda:0", 0), (True, "cuda:0", 1), (True, "cuda:1", 4), (True, "cpu", 0),
])
def test_inactive_never_calls_cuda(events, enabled, device, rank):
    p = TrainingProfiler(
        {"enabled": enabled, "warmup_batches": 0, "stop_after_capture": True},
        device=torch.device(device), rank=rank
    )
    with p.batch(), p.range("train/forward"):
        pass
    p.close()
    assert events == []
    assert not p.stop_requested


def test_exact_window_and_continued_training(events):
    p = profiler()
    for i in range(5):
        with p.batch():
            events.append(("fetch", i))
    assert events.index("start") < events.index(("fetch", 1))
    assert events.index(("fetch", 2)) < events.index("stop") < events.index(("fetch", 3))
    assert events.count("start") == events.count("stop") == 1
    assert events.count("sync") == 2
    assert events.count(("enter", "train/batch")) == 2
    assert p.batches == 5


def test_exception_balances_ranges_and_stops(events):
    p = profiler(warmup_batches=0, stop_after_capture=True)
    with pytest.raises(RuntimeError, match="failure"):
        with p.batch(), p.range("train/forward"):
            raise RuntimeError("failure")
    p.close()
    assert events[-4:] == [
        ("exit", "train/forward"), ("exit", "train/batch"), "sync", "stop"
    ]
    assert events.count("stop") == 1
    assert not p.stop_requested


def test_early_close_and_new_process_counter(events):
    p = profiler(warmup_batches=0, capture_batches=10, stop_after_capture=True)
    with p.batch():
        pass
    p.close()
    with p.batch():
        pass
    assert events.count("start") == events.count("stop") == 1
    assert profiler().batches == 0
    assert not p.stop_requested
    validate_resume_config({}, {"profiling": {"enabled": True}})


@pytest.mark.parametrize("config", [
    {"warmup_batches": -1}, {"capture_batches": 0}, {"capture_batches": 1.5},
    {"warmup_batches": True}, {"enabled": "false"},
    {"stop_after_capture": "true"},
])
def test_invalid_config(config):
    with pytest.raises(ValueError, match="profiling"):
        TrainingProfiler(config)


def test_capture_stop_is_propagated_to_nonprofiling_rank(events, monkeypatch):
    import trainer as trainer_module

    p = profiler(warmup_batches=0, capture_batches=1, stop_after_capture=True)
    with p.batch():
        assert not p.stop_requested
    assert p.stop_requested
    assert events[-1] == "stop"

    contributed = []

    def collective(stop, distributed):
        assert distributed
        contributed.append(stop.item())
        return torch.tensor(1)  # Sum includes rank zero's request on both ranks.

    monkeypatch.setattr(trainer_module, "reduce_sum", collective)
    for local_stop in (p.stop_requested, False):
        trainer = trainer_module.Trainer.__new__(trainer_module.Trainer)
        trainer.device = torch.device("cpu")
        trainer.distributed = True
        trainer._stopped = local_stop
        assert trainer._sync_stop_requested()
        assert trainer._stopped
    assert contributed == [1, 0]


def test_regular_batch_transfer_is_inside_capture(events):
    from trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device("cuda:0")
    trainer.profiler = profiler(warmup_batches=0, capture_batches=1)
    trainer._train_step = Mock()
    x, y = Mock(device=torch.device("cpu")), Mock(device=torch.device("cpu"))

    def transfer(device):
        assert events[-1] == ("enter", "train/cpu_to_gpu")
        assert device == trainer.device
        return Mock(device=device)

    x.to.side_effect = y.to.side_effect = transfer
    with trainer.profiler.batch():
        trainer.train_batch(x, y)
    x.to.assert_called_once_with(trainer.device)
    y.to.assert_called_once_with(trainer.device)
    trainer._train_step.assert_called_once()
    assert events.count(("enter", "train/cpu_to_gpu")) == 1


@pytest.mark.parametrize("snapshots,expected_steps", [(False, 1), (True, 3)])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("stop_after_capture", [False, True])
def test_trainer_capture_and_snapshot_updates(
    events, snapshots, expected_steps, enabled, stop_after_capture
):
    from trainer import LpLoss, Trainer
    from stft.timing_utils import Timer

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, grid):
            return [x[:, -1] * self.weight]

    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device("cpu")
    trainer.profiler = profiler(
        enabled=enabled, warmup_batches=0, capture_batches=1,
        stop_after_capture=stop_after_capture,
    )
    trainer.train_sampler = Mock()
    trainer.epoch = 0
    trainer.num_levels = trainer.num_in_states = trainer.cond_time = 1
    trainer.use_snapshots = snapshots
    trainer.distributed = False
    trainer.num_optimizer_steps = 100  # Resumed optimizer count must not delay capture.
    trainer.model = TinyModel()
    trainer.grid = None
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
    trainer.myloss = LpLoss(size_average=False)
    trainer.timer = Timer(trainer.device)
    trainer._stopped = False
    snapshot = torch.ones(2, 4, 1, 2, 2)
    batch = snapshot if snapshots else (snapshot[:, :1], snapshot[:, 1])

    class Loader:
        def __len__(self):
            return 2

        def __iter__(self):
            for _ in range(2):
                if enabled:
                    assert ("enter", "train/dataloader_next") in events
                yield batch

    trainer.train_loader = Loader()
    trainer.train_epoch()
    batch_count = 1 if enabled and stop_after_capture else 2
    assert trainer.num_optimizer_steps == 100 + batch_count * expected_steps
    assert trainer._stopped == (enabled and stop_after_capture)
    assert events.count("start") == events.count("stop") == int(enabled)
    for label in ("step", "forward", "loss", "zero_grad", "backward", "grad_clip", "optimizer_step"):
        assert events.count(("enter", f"train/{label}")) == expected_steps * int(enabled)
    assert events.count(("enter", "train/dataloader_next")) == int(enabled)
    assert events.count(("enter", "train/cpu_to_gpu")) == int(snapshots and enabled)
    # This constant-input relative-L2 problem has a gradient of -1 per update.
    assert trainer.model.weight.item() == pytest.approx(0.5 + 0.01 * batch_count * expected_steps)


LEVEL_MODULES = ("patchify", "spectral", "spatial", "block", "unpatchify")


def tiny_stft():
    from stft.model import StFT

    torch.manual_seed(0)
    return StFT(
        cond_time=2, num_vars=3, patch_sizes=((8, 8), (4, 4)), overlaps=((1, 1), (1, 1)),
        in_channels=6, out_channels=1, modes=((3, 3), (3, 3)), img_size=(16, 16),
        lift_channel=8, dim=16, vit_depth=(1, 1), num_heads=2, mlp_dim=16,
    )


def tiny_inputs():
    torch.manual_seed(1)
    return torch.randn(2, 2, 1, 16, 16), torch.rand(2, 16, 16)


def ranges(events, kind):
    return [e for e in events if isinstance(e, tuple) and e[0] in ("start", "end")
            and e[1].startswith(kind)]


def assert_balanced(events):
    open_ranges = []
    for kind, name in ranges(events, ""):
        if kind == "start":
            open_ranges.append(name)
        else:
            assert open_ranges.pop() == name  # properly nested
    assert open_ranges == []


def test_module_ranges_cover_forward_and_backward(events):
    model = tiny_stft()
    p = profiler(warmup_batches=0, capture_batches=1)
    p.attach_model(model)
    x, grid = tiny_inputs()
    with p.batch():
        outputs = model(x, grid)
        backward_at = len(events)
        sum(out.sum() for out in outputs).backward()
    forward, backward = events[:backward_at], events[backward_at:]
    assert_balanced(forward)
    assert_balanced(backward)
    for level in (0, 1):
        for name in LEVEL_MODULES:
            assert forward.count(("start", f"fwd/L{level}/{name}")) == 1
            # Patchify input never requires grad, so it has no backward work.
            assert backward.count(("start", f"bwd/L{level}/{name}")) == int(name != "patchify")
    # Backward visits levels in reverse; each block's paths are nested in it.
    starts = [name for kind, name in ranges(backward, "bwd/") if kind == "start"]
    assert starts == [
        "bwd/L1/unpatchify", "bwd/L1/block", "bwd/L1/spectral", "bwd/L1/spatial",
        "bwd/L0/unpatchify", "bwd/L0/block", "bwd/L0/spectral", "bwd/L0/spatial",
    ]


def test_module_hooks_removed_after_capture(events):
    model = tiny_stft()
    p = profiler(warmup_batches=0, capture_batches=1)
    p.attach_model(model)
    x, grid = tiny_inputs()
    with p.batch():
        sum(out.sum() for out in model(x, grid)).backward()
    events.clear()
    sum(out.sum() for out in model(x, grid)).backward()
    assert events == []
    for module in model.modules():
        assert not module._forward_pre_hooks and not module._forward_hooks
    for param in model.parameters():
        assert not param._post_accumulate_grad_hooks


def test_module_ranges_no_grad_forward(events):
    model = tiny_stft()
    p = profiler(warmup_batches=0, capture_batches=1)
    p.attach_model(model)
    x, grid = tiny_inputs()
    with p.batch(), torch.no_grad():
        model(x, grid)
    assert_balanced(events)
    assert ranges(events, "bwd/") == []
    assert len(ranges(events, "fwd/")) == 2 * 2 * len(LEVEL_MODULES)


def test_module_ranges_inactive_outside_window(events):
    model = tiny_stft()
    p = profiler(warmup_batches=1, capture_batches=1)
    p.attach_model(model)
    x, grid = tiny_inputs()
    with p.batch():  # warmup
        sum(out.sum() for out in model(x, grid)).backward()
    assert ranges(events, "") == []


@pytest.mark.parametrize("enabled,device,rank", [
    (False, "cuda:0", 0), (True, "cuda:0", 1), (True, "cpu", 0),
])
def test_attach_model_noop_when_disabled(enabled, device, rank):
    model = tiny_stft()
    p = TrainingProfiler({"enabled": enabled}, device=torch.device(device), rank=rank)
    p.attach_model(model)
    assert all(not m._forward_pre_hooks for m in model.modules())


def test_attach_model_ignores_other_models():
    p = profiler()
    model = torch.nn.Linear(2, 2)
    p.attach_model(model)
    assert not model._forward_pre_hooks
