from types import SimpleNamespace

import pytest

from cscience.features.net_connector import batch, gpu_worker


@pytest.fixture(autouse=True)
def cleanup():
    yield
    batch.finish(False)


def test_results_follow_input_order():
    assert batch.ordered({1: "b", 0: "a"}, 2) == ["a", "b"]
    with pytest.raises(ValueError):
        batch.ordered({0: 1, 2: 2}, 2)
    batch.stage("clip", [b"same", b"same"], [[1], [2]])
    assert batch.take("clip", bytearray(b"same")) == [1]
    assert batch.take("clip", b"same") == [2]
    batch.finish()
    assert batch.take("clip", b"same") is None


def test_cross_provider_and_incomplete_consumption_fail_closed():
    batch.stage("clip", [b"a"], [[1]])
    with pytest.raises(RuntimeError):
        batch.take("clip-siglip", b"a")
    with pytest.raises(RuntimeError):
        batch.take("clip", b"b")
    with pytest.raises(RuntimeError):
        batch.finish()
    assert batch.take("clip", b"a") is None


def test_pinned_worker_and_limit(monkeypatch):
    original = {"preferred_device": "cuda:1"}
    assert gpu_worker.pinned(original) == original
    monkeypatch.setattr(gpu_worker, "_device", "GPU-test")
    assert gpu_worker.pinned(original) == dict(preferred_device="cuda:0", force_device=True)
    assert original["preferred_device"] == "cuda:1"
    monkeypatch.setitem(gpu_worker._active, "clip", (lambda inputs: [[1]], 2))
    with pytest.raises(ValueError):
        gpu_worker._predict("clip", [b"x"] * 2)
    with pytest.raises(ValueError):
        gpu_worker._predict("clip", [b"x"] * 3)


def test_physical_allocation_and_visible_order(monkeypatch):
    from cscience.features.net_connector.gpu_check import select

    assert select(["GPU-A", "GPU-B"], "1,0") == ["GPU-B", "GPU-A"]
    for invalid in ("0,0", "2", "-1", "0,", ""):
        with pytest.raises(ValueError):
            select(["GPU-A", "GPU-B"], invalid)
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                           get_device_properties=lambda ordinal: SimpleNamespace(name="mock"))
    torch = SimpleNamespace(cuda=cuda)
    monkeypatch.setattr(gpu_worker, "devices", lambda: ["GPU-A"])
    assert gpu_worker._verify(torch, "GPU-A") == "mock"
    with pytest.raises(RuntimeError):
        gpu_worker._verify(torch, "GPU-B")
    cuda.device_count = lambda: 2
    with pytest.raises(RuntimeError):
        gpu_worker._verify(torch, "GPU-A")
