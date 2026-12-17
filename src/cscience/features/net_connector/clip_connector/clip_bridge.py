import io
import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from PIL import Image
from .. import batch, gpu_worker

from cscience.features.api.config.config_mode import ConfigMode
from cscience.features.clip import ClipConnector
from cscience.features.clip.clip_config import ClipConfig


class ClipBridge:
    """Expose one named OpenCLIP configuration through Python.NET."""

    def __init__(self, namespace: str, *, require_model: bool = False) -> None:
        self._namespace = namespace
        self._require_model = require_model
        self._connector: ClipConnector | None = None
        self._lock = Lock()

    def initialize_once(
            self,
            config_path: str | Path | None = None,
            unified_config: bool = False,
            use_file_config: bool = False,
            overrides: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the model from defaults and overrides. Repeated calls must use equivalent settings."""
        values = gpu_worker.pinned(overrides)
        if self._require_model and not {"model_name", "pretrained"} <= values.keys():
            raise ValueError(f"{self._namespace} requires model_name and pretrained.")

        mode = ConfigMode.IN_MEMORY
        path = None

        if use_file_config:
            if config_path is None or not str(config_path).strip():
                raise ValueError("File-backed configuration requires a directory.")

            directory = Path(config_path).expanduser()
            if not directory.is_dir():
                raise NotADirectoryError(directory)

            mode = ConfigMode.UNIFIED_CONFIG if unified_config else ConfigMode.CONFIG_PER_FEATURE
            path = directory / "configurations.json" if unified_config else directory

        config = ClipConfig.load_defaults(namespace=self._namespace, overrides=values, mode=mode, config_path=path)
        if use_file_config and config.config_path.is_dir():
            raise IsADirectoryError(config.config_path)

        with self._lock:
            connector = self._connector or ClipConnector(config)
            active = connector.feature.config
            same_storage = active.mode == mode and (not use_file_config or active.config_path == config.config_path)

            if type(active) is not type(config) or not same_storage or active.model_dump() != config.model_dump():
                raise ValueError(f"{self._namespace} is already initialized with different settings.")

            self._connector = connector

    def _get_connector(self) -> ClipConnector:
        if self._connector is None:
            raise RuntimeError(f"Call initialize_once() before using {self._namespace}.")
        return self._connector

    def get_feature_info(self) -> str:
        """Return the active model configuration and device as JSON."""
        return json.dumps(asdict(self._get_connector().get_feature_info()), default=vars)

    def get_service_info(self) -> str:
        """Return the connector's public operations as JSON."""
        return json.dumps(asdict(self._get_connector().get_service_info()), default=vars)

    def embed_text(self, text: str) -> list[float]:
        """Embed one text query with the active model."""
        return self._get_connector().text(text)

    def embed_image(self, encoded_image_bytes: bytes) -> list[float]:
        """Decode an image and embed its RGB pixels with the active model."""
        prepared = batch.take(self._namespace, encoded_image_bytes)
        if prepared is not None:
            return prepared
        with Image.open(io.BytesIO(encoded_image_bytes)) as source, source.convert("RGB") as rgb:
            return self._get_connector().image(rgb)

    def embed_image_batch(self, inputs: list[bytes]) -> list[list[float]]:
        if not inputs:
            return []
        with batch.decode(inputs) as images:
            rows = batch.ordered(self._get_connector().image_batch(images), len(inputs))
        if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Inconsistent embedding dimensions")
        return rows
