import logging

from .model_relay_sampler import (
    NODE_CLASS_MAPPINGS as RELAY_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as RELAY_NODE_DISPLAY_NAME_MAPPINGS,
)
from .schedule_relay import ModelRelaySamplerDualSchedule, _ModelRelayScheduleSecondStage

NODE_CLASS_MAPPINGS = {
    **RELAY_NODE_CLASS_MAPPINGS,
    "ModelRelaySamplerDualSchedule": ModelRelaySamplerDualSchedule,
    "ModelRelayScheduleSecondStage": _ModelRelayScheduleSecondStage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **RELAY_NODE_DISPLAY_NAME_MAPPINGS,
    "ModelRelaySamplerDualSchedule": "模型接力采样器（双采·独立时间表）",
}

WEB_DIRECTORY = "./js"

try:
    from .qwen_image_2_1_speedup import (
        NODE_CLASS_MAPPINGS as QWEN_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as QWEN_NODE_DISPLAY_NAME_MAPPINGS,
    )
except ImportError as exc:
    # Older ComfyUI installs can still use the original relay nodes.
    logging.warning(
        "ComfyUI Model Relay Sampler: Qwen Image 2.1 nodes were not loaded (%s). "
        "A ComfyUI installation with Qwen Image 2.1 support is required.",
        exc,
    )
else:
    NODE_CLASS_MAPPINGS.update(QWEN_NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(QWEN_NODE_DISPLAY_NAME_MAPPINGS)

try:
    from .smart_memory import (
        NODE_CLASS_MAPPINGS as MEMORY_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MEMORY_NODE_DISPLAY_NAME_MAPPINGS,
    )
except ImportError as exc:
    logging.warning("ComfyUI Model Relay Sampler: smart memory nodes were not loaded (%s).", exc)
else:
    NODE_CLASS_MAPPINGS.update(MEMORY_NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(MEMORY_NODE_DISPLAY_NAME_MAPPINGS)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
