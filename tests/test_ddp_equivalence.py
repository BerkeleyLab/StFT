"""Compare one StFT forward/backward pass against a full-batch reference.

Run from the repository root inside an appropriate allocation (two GPUs for
this example)::

    module load pytorch
    OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=2 \
        -m pytest -q tests/test_ddp_equivalence.py

CPU/Gloo also works when CUDA is not visible. Direct Slurm launches use the
same rank and rendezvous environment required by train.py. Ordinary
single-process pytest runs skip these tests. No data files or W&B run needed.

Run inside a two-GPU allocation with: 

module load pytorch
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=2 \
    -m pytest -q tests/test_ddp_equivalence.py
"""

import copy

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from stft import StFT, get_grid
from stft.distributed import (
    cleanup_distributed,
    distributed_launch_detected,
    setup_distributed,
)


@pytest.fixture(scope="module")
def distributed_context():
    if not distributed_launch_detected():
        pytest.skip("Launch with torchrun or direct Slurm using at least two ranks")
    try:
        context = setup_distributed()
        if context[3] < 2:
            pytest.skip("DDP equivalence requires at least two ranks")
        yield context
    finally:
        cleanup_distributed()


def _training_loss(outputs, target):
    """Match Trainer.train_batch's residual sum and sample/channel mean."""
    count = target.shape[0] * target.shape[1]
    prediction = sum(output.reshape(count, -1) for output in outputs)
    target = target.reshape(count, -1)
    # Inline LpLoss.rel's formula to avoid importing training-only dependencies
    # (W&B, OmegaConf, etc.) into this standalone model test.
    relative_l2 = (prediction - target).norm(p=2, dim=1) / target.norm(p=2, dim=1)
    return relative_l2.sum() / count


def _assert_close(actual, expected, label):
    # FP32 FFT/attention kernels can differ slightly with local batch size.
    torch.testing.assert_close(
        actual, expected, rtol=1e-4, atol=1e-6,
        msg=lambda message: f"{label}: {message}",
    )


@pytest.mark.parametrize("condition_blocks", [True, False])
def test_ddp_forward_backward(distributed_context, condition_blocks):
    device, _, rank, world_size = distributed_context
    # Generate identical full batches on every rank using a private CPU RNG.
    # Distinct rank slices make a missing gradient reduction observable.
    generator = torch.Generator().manual_seed(1234)
    local_batch, channels, height, width = 2, 2, 16, 16
    batch = local_batch * world_size
    full_input = torch.randn(batch, 2, channels, height, width, generator=generator)
    target = torch.randn(batch, channels, height, width, generator=generator).to(device)
    grid = get_grid(height, width).to(device)

    torch.manual_seed(42)
    model = StFT(
        cond_time=2, num_vars=channels + 2,
        patch_sizes=((8, 8), (4, 4)), overlaps=((1, 1), (1, 1)),
        in_channels=2 * (channels + 2), out_channels=channels,
        modes=((3, 3), (3, 3)), img_size=(height, width),
        lift_channel=8, dim=16, vit_depth=(1, 1), num_heads=2,
        mlp_dim=16, condition_blocks=condition_blocks,
    ).to(device).train()
    # Use the same DDP wrapping options as Trainer.build_model.
    kwargs = (
        {"device_ids": [device.index], "output_device": device.index}
        if device.type == "cuda" else {}
    )
    ddp_model = DistributedDataParallel(model, **kwargs)
    reference = copy.deepcopy(ddp_model.module)

    full_input = full_input.to(device).requires_grad_(True)
    reference_outputs = reference(full_input, grid)
    reference_loss = _training_loss(reference_outputs, target)
    reference_loss.backward()

    shard = slice(rank * local_batch, (rank + 1) * local_batch)
    local_input = full_input.detach()[shard].clone().requires_grad_(True)
    local_outputs = ddp_model(local_input, grid)
    local_loss = _training_loss(local_outputs, target[shard])
    local_loss.backward()

    # Complete collectives before assertions so a rank-local failure doesn't
    # leave peers waiting in a subsequent test collective.
    mean_loss = local_loss.detach().clone()
    dist.all_reduce(mean_loss)
    mean_loss /= world_size
    _assert_close(mean_loss, reference_loss.detach(), "global mean loss")
    assert len(local_outputs) == len(reference_outputs) == 2
    for level, (actual, expected) in enumerate(zip(local_outputs, reference_outputs)):
        _assert_close(actual, expected[shard], f"level {level} output, rank {rank}")

    assert local_input.grad is not None and full_input.grad is not None
    # DDP averages parameter gradients, but does not average input gradients.
    _assert_close(
        local_input.grad / world_size, full_input.grad[shard],
        f"input gradient, rank {rank}",
    )
    reference_params = dict(reference.named_parameters())
    for name, parameter in ddp_model.module.named_parameters():
        if not parameter.requires_grad:
            continue
        expected = reference_params[name]
        assert parameter.grad is not None, f"Missing DDP gradient: {name}"
        assert expected.grad is not None, f"Missing reference gradient: {name}"
        _assert_close(parameter.grad, expected.grad, f"parameter {name}, rank {rank}")
