import io
import json
import os
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from .. import batch, gpu_worker
from cscience.features.api.config.config_mode import ConfigMode
from cscience.features.api.datatypes.base.structural.spatial_vector_batch_data import SpatialVectorBatchData
from cscience.features.clip import ClipConnector
from cscience.features.clip.clip_config import ClipConfig
from cscience.features.clip_spatial import ClipSpatialConnector
from cscience.features.clip_spatial.clip_spatial_config import ClipSpatialConfig
from cscience.features.clip_spatial.clip_spatial_datatypes.spatial_score_vector_batch import SpatialScoreVectorBatch

_connector: ClipSpatialConnector | None = None


def initialize_once(config_path: str | None = None, unified_config: bool = False, *,
                    overrides: dict | None = None) -> None:
    global _connector
    values = gpu_worker.pinned(overrides)
    if values or config_path is None:
        cfg = ClipSpatialConfig.load_defaults(overrides=values, mode=ConfigMode.IN_MEMORY)
    else:
        ClipSpatialConfig.set_default_config_directory(config_path)
        mode = ConfigMode.UNIFIED_CONFIG if unified_config else ConfigMode.CONFIG_PER_FEATURE
        cfg = ClipSpatialConfig(config_path=config_path, mode=mode)
    if _connector is not None:
        if _connector.feature.config.model_dump() != cfg.model_dump():
            raise ValueError("clip-spatial already initialized with a different profile")
        return
    _connector = ClipSpatialConnector(cfg)


def _get_connector() -> ClipSpatialConnector:
    if _connector is None:
        raise RuntimeError(
            "The CLIP SPATIAL connector has not been initialized. "
            "Call initialize_once() first."
        )
    return _connector

def get_feature_info() -> str:
    data = _get_connector().get_feature_info()
    return json.dumps(asdict(data),default=vars)

def get_service_info() -> str:
    data = _get_connector().get_service_info()
    return json.dumps(asdict(data), default=vars)


def image_regions(encoded_image_bytes: bytes) ->  SpatialVectorBatchData[list[float]]:
    prepared = batch.take("clip-spatial", encoded_image_bytes)
    if prepared is not None:
        return prepared
    image = Image.open(io.BytesIO(encoded_image_bytes)).convert("RGB")
    return _get_connector().image_regions(image)

def score_regions(text: list[str], vectors:  SpatialVectorBatchData[list[float]]) -> SpatialScoreVectorBatch:
        return _get_connector().score_regions(text, vectors)

def embed_text(text: str) -> list[float]:
    return _get_connector().text(text)


def image_regions_batch(inputs: list[bytes]) -> list:
    if not inputs:
        return []
    with batch.decode(inputs) as images:
        return _get_connector().image_region_batch(images).split_images(len(inputs))
