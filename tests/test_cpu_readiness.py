"""CPU regression checks, no GPU allocation or real socket binding."""
import builtins
import errno
import random
import sys
from types import SimpleNamespace

import pytest

import colab_pilot_v3 as runner
import expkit


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps", "mlx"])
def test_seeding_uses_only_selected_optional_gpu_backend(monkeypatch, device):
    calls = []
    torch = SimpleNamespace(
        random=SimpleNamespace(default_generator=SimpleNamespace(manual_seed=lambda n: calls.append(("torch", n)))),
        manual_seed=lambda n: pytest.fail("torch.manual_seed also seeds unselected GPU backends"),
        cuda=SimpleNamespace(is_available=lambda: True,
                             manual_seed_all=lambda n: calls.append(("cuda", n))),
        mps=SimpleNamespace(manual_seed=lambda n: calls.append(("mps", n))),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    numpy = SimpleNamespace(random=SimpleNamespace(seed=lambda n: calls.append(("numpy", n))))
    mlx = SimpleNamespace(random=SimpleNamespace(seed=lambda n: calls.append(("mlx", n))))
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            return torch
        if name == "numpy":
            return numpy
        if name == "mlx.core":
            assert device == "mlx", "unselected MLX runtime initialized"
            return SimpleNamespace(core=mlx)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    expkit.set_seeds(17, device=device)
    first = random.random()
    expkit.set_seeds(17, device=device)
    assert random.random() == first
    expected = [("numpy", 17), ("torch", 17)]
    if device != "cpu":
        expected.append((device, 17))
    assert calls == expected * 2


def test_real_cpu_seeding_does_not_import_mlx():
    import numpy as np
    expkit.set_seeds(31)
    values = (random.random(), float(np.random.rand()))
    expkit.set_seeds(31)
    assert values == (random.random(), float(np.random.rand()))
    assert "mlx.core" not in sys.modules


def test_mlx_requires_compute_approval(monkeypatch):
    monkeypatch.setattr(expkit, "approval_status", lambda: None)
    with pytest.raises(SystemExit, match="needs Hari's approval"):
        expkit.require_approval({"device": "mlx", "platform": "mac"})


@pytest.mark.parametrize("error", [errno.EPERM, errno.EACCES, errno.EADDRNOTAVAIL])
def test_port_selection_preserves_non_occupancy_errors(monkeypatch, error):
    closed = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def setsockopt(self, *args):
            pass

        def bind(self, addr):
            raise OSError(error, "test failure")

    monkeypatch.setattr(runner.socket, "socket", lambda *args: Socket())
    with pytest.raises(OSError) as caught:
        runner.find_free_port([18080, 18081])
    assert caught.value.errno == error
    assert closed == [True]


def test_busy_port_is_skipped_and_all_sockets_close(monkeypatch):
    closed = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def setsockopt(self, *args):
            pass

        def bind(self, addr):
            if addr[1] == 18080:
                raise OSError(errno.EADDRINUSE, "busy")

    monkeypatch.setattr(runner.socket, "socket", lambda *args: Socket())
    assert runner.find_free_port(iter([18080, 18081])) == (18081, [18080])
    assert closed == [True, True]
    with pytest.raises(RuntimeError, match="18080"):
        runner.find_free_port(iter([18080]))
