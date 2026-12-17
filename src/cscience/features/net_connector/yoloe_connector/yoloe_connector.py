import json
from contextlib import ExitStack
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

from PIL import Image
from .. import batch, gpu_worker

from cscience.features.api.config.config_mode import ConfigMode
from cscience.features.yoloe import YoloeConfig, YoloeConnector

_connector: YoloeConnector | None = None
_init_lock = Lock()


def initialize_once(config_path: str | Path | None = None, unified_config: bool = False,
                    use_file_config: bool = False, overrides: dict[str, Any] | None = None) -> None:
    """Initialize YOLOE from defaults and overrides. Repeated calls must use the same settings."""
    mode, path = ConfigMode.IN_MEMORY, None
    if use_file_config:
        if config_path is None or not str(config_path).strip():
            raise ValueError("File-backed configuration requires a configuration directory.")
        directory = Path(config_path).expanduser()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        mode = ConfigMode.UNIFIED_CONFIG if unified_config else ConfigMode.CONFIG_PER_FEATURE
        path = directory / "configurations.json" if unified_config else directory

    config = YoloeConfig.load_defaults(overrides=gpu_worker.pinned(overrides), mode=mode, config_path=path)
    if use_file_config and config.config_path.is_dir():
        raise IsADirectoryError(config.config_path)

    global _connector
    with _init_lock:
        if _connector is None:
            _connector = YoloeConnector(config)
            return
        active = _connector.feature.config
        if (active.model_dump() != config.model_dump() or active.mode != mode
                or (use_file_config and active.config_path != config.config_path)):
            raise ValueError("YOLOE is already initialized with different settings.")


def _get_connector() -> YoloeConnector:
    if _connector is None:
        raise RuntimeError("Call initialize_once() before using the YOLOE connector.")
    return _connector


def get_feature_info() -> str:
    """Return the active YOLOE configuration and device as JSON."""
    return json.dumps(asdict(_get_connector().get_feature_info()))


def get_service_info() -> str:
    """Return the core YOLOE service description as JSON."""
    return json.dumps(asdict(_get_connector().get_service_info()))


def _decode_image(encoded: bytes) -> Image.Image:
    with Image.open(BytesIO(encoded)) as source:
        return source.convert("RGB")


def classify_image(encoded_image_bytes: bytes) -> str:
    """Return JSON with image dimensions and labelled boxes in original pixel coordinates."""
    prepared = batch.take("yoloe", encoded_image_bytes)
    if prepared is not None:
        return prepared
    connector = _get_connector()
    with _decode_image(encoded_image_bytes) as image:
        return json.dumps(asdict(connector.classify(image)))


def classify_image_batch(encoded_images: list[bytes]) -> str:
    """Return a JSON array with a detection result at every input position."""
    connector = _get_connector()
    with ExitStack() as stack:
        images = [stack.enter_context(_decode_image(encoded)) for encoded in encoded_images]
        results = connector.classify_batch(images)
        return json.dumps([asdict(row) for row in batch.ordered(results, len(images))])
