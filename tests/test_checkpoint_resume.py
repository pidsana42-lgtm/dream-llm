import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from dream_subspace import NullspaceOptimizerWrapper


def make_training_state(mode, alternate=False):
    torch.manual_seed(69 if alternate else 67)
    model = nn.Sequential(nn.Linear(8, 5), nn.Linear(5, 2))
    basis = torch.linalg.qr(torch.randn(8, 3)).Q
    optimizer = NullspaceOptimizerWrapper(torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.1),
                                          {"0": model[0]}, {"0": basis}, anchor_mode=mode, chunk_rows=3)
    return model, optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)


def advance(model, optimizer, scheduler, count):
    for _ in range(count):
        optimizer.zero_grad()
        model(torch.randn(3, 8)).square().mean().backward()
        optimizer.step()
        scheduler.step()


def save(path, model, optimizer, scheduler):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, path)


def child(source, target, mode):
    model, optimizer, scheduler = make_training_state(mode, alternate=True)
    state = torch.load(source, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    advance(model, optimizer, scheduler, 600)
    save(target, model, optimizer, scheduler)


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_identical(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_identical(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("mode", ["sketch", "full"])
def test_resume_in_fresh_process(tmp_path, mode):
    model, optimizer, scheduler = make_training_state(mode)
    source, child_file, uninterrupted = (tmp_path / name for name in ("checkpoint.pt", "resumed.pt", "direct.pt"))
    advance(model, optimizer, scheduler, 400)
    save(source, model, optimizer, scheduler)
    advance(model, optimizer, scheduler, 600)
    save(uninterrupted, model, optimizer, scheduler)
    root = Path(__file__).resolve().parents[1]
    paths = [str(root / "src")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, __file__, str(source), str(child_file), mode],
                   cwd=root, env=env, check=True, timeout=60)
    assert_identical(torch.load(uninterrupted, weights_only=True), torch.load(child_file, weights_only=True))


def test_legacy_requires_explicit_reanchor_and_invalid_schema_is_rejected():
    model, opt, sched = make_training_state("sketch")
    advance(model, opt, sched, 2)
    legacy = opt.optimizer.state_dict()
    with pytest.raises(ValueError, match="reanchor"):
        opt.load_state_dict(legacy)
    with torch.no_grad():
        model[0].weight.add_(.8)
    opt.load_state_dict(legacy, reanchor=True)
    anchor = opt.projectors[0][2]
    torch.testing.assert_close(anchor, model[0].weight @ opt.projectors[0][1].U)
    invalid = opt.state_dict()
    invalid["dream_nullspace"]["version"] = 2
    with pytest.raises(ValueError, match="version"):
        opt.load_state_dict(invalid)
    assert opt.projectors[0][2] is anchor
    invalid = opt.state_dict()
    invalid["dream_nullspace"]["targets"]["0"]["anchor"] = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="anchor"):
        opt.load_state_dict(invalid)
    assert opt.projectors[0][2] is anchor


if __name__ == "__main__":
    torch.set_num_threads(1)
    child(*sys.argv[1:])


def test_checkpoint_rejects_wrong_parameter_dtype_and_slot():
    model, opt, _ = make_training_state("sketch")
    checkpoint = opt.state_dict()
    model.double()
    with pytest.raises(ValueError, match="dtype mismatch"):
        opt.load_state_dict(checkpoint)
    model.float()
    invalid = opt.state_dict()
    invalid["dream_nullspace"]["targets"]["0"]["slot"] = (0, 1)
    with pytest.raises(ValueError, match="layout"):
        opt.load_state_dict(invalid)
    invalid = opt.state_dict()
    invalid["dream_nullspace"]["targets"]["0"]["basis"] = torch.eye(8)[:, :2]
    with pytest.raises(ValueError, match="basis shape"):
        opt.load_state_dict(invalid)
