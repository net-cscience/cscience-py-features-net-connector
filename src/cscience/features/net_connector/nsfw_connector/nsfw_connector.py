import io
import json
from dataclasses import asdict

from PIL import Image
from .. import batch, gpu_worker
from cscience.features.api.config.config_mode import ConfigMode
from cscience.features.nsfw_image import NsfwImageConnector
from cscience.features.nsfw_image.nsfw_config import NsfwConfig
from cscience.features.nsfw_image.nsfw_image_datatypes.nsfw_prediction_data import NsfwPredictionData

_connector: NsfwImageConnector | None = None


def initialize_once(config_path: str | None = None, unified_config: bool = False, *,
                    overrides: dict | None = None) -> None:
    global _connector
    values = gpu_worker.pinned(overrides)
    if values or config_path is None:
        cfg = NsfwConfig.load_defaults(overrides=values, mode=ConfigMode.IN_MEMORY)
    else:
        NsfwConfig.set_default_config_directory(config_path)
        mode = ConfigMode.UNIFIED_CONFIG if unified_config else ConfigMode.CONFIG_PER_FEATURE
        cfg = NsfwConfig(mode=mode)
    if _connector is not None:
        if _connector.feature.config.model_dump() != cfg.model_dump():
            raise ValueError("nsfw already initialized with a different profile")
        return
    _connector = NsfwImageConnector(cfg)


def _get_connector() -> NsfwImageConnector:
    if _connector is None:
        raise RuntimeError(
            "The NSFW connector has not been initialized. "
            "Call initialize_once() first."
        )
    return _connector

def get_feature_info() -> str:
    data = _get_connector().get_feature_info()
    return json.dumps(asdict(data),default=vars)

def get_service_info() -> str:
    data = _get_connector().get_service_info()
    return json.dumps(asdict(data), default=vars)

def classify_image(encoded_image_bytes: bytes) -> NsfwPredictionData:
    prepared = batch.take("nsfw", encoded_image_bytes)
    if prepared is not None:
        return prepared
    image = Image.open(io.BytesIO(encoded_image_bytes)).convert("RGB")
    return _get_connector().classify(image)


def classify_image_batch(inputs: list[bytes]) -> list:
    if not inputs:
        return []
    with batch.decode(inputs) as images:
        return batch.ordered(_get_connector().classify_batch(images), len(inputs))
