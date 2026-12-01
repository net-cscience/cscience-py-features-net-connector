import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from ultralytics.engine.results import Results
from ultralytics.utils import ASSETS

from cscience.features.api import ConversionRegistry, FeatureBase
from cscience.features.net_connector.yoloe_connector import yoloe_connector as bridge
from cscience.features.yoloe import yoloe_feature


@pytest.fixture(autouse=True)
def isolate_bridge(monkeypatch):
    monkeypatch.setattr(bridge, "_connector", None)
    monkeypatch.setattr(FeatureBase, "_instances", {})
    ConversionRegistry.get_instance()
    monkeypatch.setattr(ConversionRegistry, "_converters", {})


@pytest.fixture
def prepare(monkeypatch):
    def predict(source, **kwargs):
        assert all(im.mode == "RGB" for im in source)
        return [Results(np.asarray(im), "image", {0: "fish"},
                        boxes=torch.tensor([[1, 2, 8, 6, 0.75, 0]] if im.width == 12 else []).reshape(-1, 6))
                for im in source]
    factory = Mock(return_value=Mock(predict=predict))
    monkeypatch.setattr(yoloe_feature, "prepare_model", factory)
    return factory


def encode(image, fmt):
    with BytesIO() as output:
        image.save(output, format=fmt)
        return output.getvalue()


def test_encoded_images_and_ordered_results(prepare):
    bridge.initialize_once(overrides={"template_name": "mvk", "preferred_device": "cpu"})
    png = encode(Image.new("RGBA", (12, 9)), "PNG")
    jpeg = encode(Image.new("L", (4, 5)), "JPEG")
    single = json.loads(bridge.classify_image(png))
    assert single == {"width": 12, "height": 9, "detections": [{"label": "fish", "confidence": 0.75, "xyxy": [1, 2, 8, 6]}]}
    assert json.loads(bridge.classify_image_batch([jpeg, png])) == [{"width": 4, "height": 5, "detections": []}, single]
    assert json.loads(bridge.classify_image_batch([])) == []
    with pytest.raises(OSError):
        bridge.classify_image_batch([png, png[:44]])
    assert json.loads(bridge.get_feature_info())["configuration"]["template_name"] == "mvk"
    assert json.loads(bridge.get_service_info())["identifier"] == "yoloe"


def test_initialization_failure_can_be_retried(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="initialize_once"):
        bridge.classify_image_batch([])
    with pytest.raises(FileNotFoundError, match="mvk.npz"):
        bridge.initialize_once(overrides={"template_folder": str(tmp_path), "template_name": "mvk", "embedding_mode": "use-embedding"})

    prepare = Mock()
    monkeypatch.setattr(yoloe_feature, "prepare_model", prepare)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: bridge.initialize_once(), range(8)))
    prepare.assert_called_once()
    with pytest.raises(ValueError, match="different settings"):
        bridge.initialize_once(overrides={"template_name": "lhe"})
    assert json.loads(bridge.get_feature_info())["namespace"] == "yoloe"


@pytest.mark.parametrize("unified", [False, True])
def test_file_backed_configuration_is_opt_in(prepare, tmp_path, unified):
    directory = str(tmp_path)
    with pytest.raises(NotADirectoryError):
        bridge.initialize_once(str(tmp_path / "missing"), unified, True)
    options = {"template_name": "mvk", "embedding_mode": "create-new-embedding"}
    name = "configurations.json" if unified else "yoloe-mvk.json"
    target = tmp_path / name
    target.write_text("{}", encoding="utf-8")
    bridge.initialize_once(tmp_path, unified, True, options)
    bridge.initialize_once(directory, unified, True, options)
    config = prepare.call_args.args[0]
    assert config.config_path == target
    assert config.embedding_mode == "create-new-embedding"
    assert target.read_text(encoding="utf-8") == "{}"
    prepare.assert_called_once()


@pytest.mark.skipif(not os.environ.get("YOLOE_TEST_CHECKPOINT"), reason="Set YOLOE_TEST_CHECKPOINT to run CPU inference.")
def test_checkpoint_detects_bus_in_encoded_images(tmp_path):
    checkpoint = Path(os.environ["YOLOE_TEST_CHECKPOINT"]).resolve(strict=True)
    (tmp_path / "bus").mkdir()
    with Image.open(ASSETS / "bus.jpg") as source:
        source.crop((12, 220, 802, 745)).save(tmp_path / "bus" / "reference.png")
        first = encode(source, "JPEG")
        second = encode(source.resize((410, 370)), "PNG")
        width, height = source.size
    (tmp_path / "templates-traffic.json").write_text('{"images":{"bus":"bus"}}')
    bridge.initialize_once(overrides={"template_folder": str(tmp_path), "template_name": "traffic",
                                      "embedding_mode": "create-new-embedding", "model_name": str(checkpoint),
                                      "preferred_device": "cpu"})
    assert (tmp_path / "traffic.npz").is_file()
    one = json.loads(bridge.classify_image(first))
    assert one["width"] == width and one["height"] == height
    assert any(d["label"] == "bus" and 0 < d["confidence"] <= 1 for d in one["detections"])
    batch = json.loads(bridge.classify_image_batch([first, second]))
    assert [(r["width"], r["height"]) for r in batch] == [(width, height), (410, 370)]
    for result in batch:
        assert result["detections"]
        for detection in result["detections"]:
            left, top, right, bottom = detection["xyxy"]
            assert 0 <= left < right <= result["width"] and 0 <= top < bottom <= result["height"]
