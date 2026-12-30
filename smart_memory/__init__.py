from .nodes import SmartUnloadTextEncoder, SmartVAEMemory

# The parent package uses ComfyUI's mapping entry point. Keep the V3 schemas
# as the single source of node IDs and display names.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for node_cls in (SmartUnloadTextEncoder, SmartVAEMemory):
    schema = node_cls.GET_SCHEMA()
    NODE_CLASS_MAPPINGS[schema.node_id] = node_cls
    NODE_DISPLAY_NAME_MAPPINGS[schema.node_id] = schema.display_name
