from comfy_api.latest import ComfyExtension, io

from .dual_scheduled_lora import DualScheduledLora

WEB_DIRECTORY = "./web"


class DualScheduledLoraExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [DualScheduledLora]


async def comfy_entrypoint() -> DualScheduledLoraExtension:
    return DualScheduledLoraExtension()
