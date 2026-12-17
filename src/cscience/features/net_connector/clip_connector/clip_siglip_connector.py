"""Python.NET entry point for the SigLIP checkpoint selected by the caller."""

from .clip_bridge import ClipBridge

_bridge = ClipBridge("clip-siglip", require_model=True)

initialize_once = _bridge.initialize_once
get_feature_info = _bridge.get_feature_info
get_service_info = _bridge.get_service_info
embed_text = _bridge.embed_text
embed_image = _bridge.embed_image
embed_image_batch = _bridge.embed_image_batch
