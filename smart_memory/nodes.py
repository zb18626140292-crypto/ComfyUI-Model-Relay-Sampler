"""Release the connected CLIP before sampling and budget VRAM before VAE decode."""
import json
import logging
from time import perf_counter

import torch

import comfy.model_management as mm
from comfy_api.latest import io

from .policy import MIB, budget, feedback, margin

AUTO = "自动管理"


def _resident(patcher, device):
    if patcher is None:
        return []
    return [entry for entry in mm.current_loaded_models
            if entry.device == device and entry.model is not None and patcher.is_clone(entry.model)]


def _loaded(patcher, device):
    return sum(entry.model_loaded_memory() for entry in _resident(patcher, device))


def _release(patcher, device, target):
    selected = _resident(patcher, device)
    if not selected:
        return "未驻留"
    # free_memory expects a total amount of free memory, not a delta. Keeping
    # all other entries protects the VAE, other models, and other workflows.
    keep = [entry for entry in mm.current_loaded_models if entry not in selected]
    mm.free_memory(target, device, keep_loaded=keep)
    return "部分卸载" if _resident(patcher, device) else "全部卸载"


class SmartUnloadTextEncoder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SmartUnloadTextEncoder", display_name="智能显存管理 · 采样前释放文本编码器",
            category="image/显存管理",
            description="同时接入正负条件。编码完成后仅释放接入的 CLIP 显存，两个条件原样送往 KSampler。只换种子可复用缓存。",
            inputs=[
                io.Conditioning.Input("positive", display_name="正向条件"),
                io.Conditioning.Input("negative", display_name="负向条件"),
                io.Clip.Input("clip", display_name="文本编码器"),
                io.Model.Input("model", display_name="采样模型（核对驻留）"),
                io.Boolean.Input("enabled", display_name="采样前释放", default=True,
                                 tooltip="开启时只卸载连接的文本编码器显存，关闭时原样传递两路条件。只换种子可复用上次的编码结果。"),
            ],
            outputs=[io.Conditioning.Output(display_name="正向条件"),
                     io.Conditioning.Output(display_name="负向条件"),
                     io.String.Output(display_name="管理记录")],
        )

    @classmethod
    def execute(cls, positive, negative, clip, model, enabled=True):
        if not enabled:
            return io.NodeOutput(positive, negative, "采样前释放已关闭，复用正负条件。")
        encoder = clip.patcher
        device = encoder.load_device
        if device.type != "cuda":
            return io.NodeOutput(positive, negative, "文本编码器未使用 CUDA。")
        start = perf_counter()
        dtypes = {}
        for weight in clip.cond_stage_model.parameters():
            dtype = str(weight.dtype)
            dtypes[dtype] = dtypes.get(dtype, 0) + weight.numel()
        torch.cuda.synchronize(device)
        info = dict(weights=dtypes, clip_before=_loaded(encoder, device),
                    model_before=_loaded(model, device), free_before=mm.get_free_memory(device))
        if _resident(encoder, device):
            # Protect all other entries including the diffusion model and VAE.
            mm.unload_model_and_clones(encoder, unload_additional_models=False)
            torch.cuda.synchronize(device)
        info.update(clip_after=_loaded(encoder, device), model_after=_loaded(model, device),
                    free_after=mm.get_free_memory(device), elapsed=round(perf_counter() - start, 5))
        text = (f"文本编码器 {info['clip_before']/MIB:.0f} → {info['clip_after']/MIB:.0f} MiB"
                f" · 采样模型 {info['model_before']/MIB:.0f} → {info['model_after']/MIB:.0f} MiB"
                f" · 耗时 {info['elapsed']:.3f} 秒")
        logging.info("[SmartUnloadTextEncoder] %s", json.dumps(info))
        return io.NodeOutput(positive, negative, text, ui={"clip_memory": [info]})


class _MeasuredVAE:
    """Forward the original VAE without mutating the loader's shared object."""
    def __init__(self, vae, key):
        self._vae = vae
        self._key = key

    def __getattr__(self, name):
        return getattr(self._vae, name)

    def decode(self, *args, **kwargs):
        device = self._vae.device
        torch.cuda.synchronize(device)
        t0 = perf_counter()
        image = self._vae.decode(*args, **kwargs)
        torch.cuda.synchronize(device)
        seconds = perf_counter() - t0
        limit, extra = feedback(self._key, seconds)
        logging.info("[SmartVAEMemory] decode=%.3fs limit=%.3fs next_extra=%dMiB", seconds, limit, extra)
        return image


class SmartVAEMemory(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SmartVAEMemory", display_name="智能显存管理 · 解码前",
            category="image/显存管理",
            description="放在采样器和标准 VAE 解码之间。将本节点的 LATENT、VAE 两个输出都接到解码器。只管理接入的模型，显存足够时保持驻留。",
            inputs=[
                io.Latent.Input("samples", display_name="采样结果"),
                io.Vae.Input("vae", display_name="VAE"),
                io.Model.Input("model", display_name="采样所用模型"),
                io.Clip.Input("clip", display_name="文本编码器", optional=True),
                io.Combo.Input("mode", options=[AUTO], default=AUTO, display_name="模式",
                               tooltip="自动时先释放文本编码器权重，仍不足再释放主模型。"),
                io.Int.Input("reserve_mib", default=768, min=0, max=4096, step=128, display_name="安全余量 MiB",
                             tooltip="在 VAE 预计用量外保留的空间，不会低于 ComfyUI 启动时的预留。"),
                io.Boolean.Input("adaptive", default=True, display_name="自适应余量",
                                 tooltip="标准 VAE 解码过慢时增加下次余量，连续三次恢复正常后逐步降低。仅自动模式生效。"),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.Latent.Output(display_name="采样结果"), io.Vae.Output(display_name="VAE"),
                     io.String.Output(display_name="管理记录")],
        )

    @classmethod
    def execute(cls, samples, vae, model, mode, reserve_mib, adaptive, clip=None):
        device = vae.device
        if device.type != "cuda" or not torch.cuda.is_available():
            return io.NodeOutput(samples, vae, "交给 ComfyUI 默认显存管理。")

        t0 = perf_counter()
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        shape = tuple(latent.shape)
        key = (cls.hidden.unique_id, str(device), type(vae.first_stage_model).__name__,
               str(vae.vae_dtype), shape, reserve_mib)
        adaptive = adaptive and mode == AUTO
        extra = margin(key) if adaptive else 0
        encoder = clip.patcher if clip is not None else None
        free = mm.get_free_memory(device)
        per_image = int(vae.memory_used_decode((1, *shape[1:]), vae.vae_dtype))
        missing_vae = max(0, vae.patcher.model_size() - _loaded(vae.patcher, device))
        target, count = budget(per_image, shape[0], missing_vae, mm.extra_reserved_memory(),
                               reserve_mib, extra, mm.get_total_memory(device))
        before_clip, before_model = _loaded(encoder, device), _loaded(model, device)
        actions = []
        if free < target:
            if before_clip:
                actions.append("文本编码器" + _release(encoder, device, target))
            if before_model and mm.get_free_memory(device) < target:
                actions.append("主模型" + _release(model, device, target))
        after = mm.get_free_memory(device)
        dtypes = {}
        for weight in (clip.cond_stage_model.parameters() if clip is not None else ()):
            dtype = str(weight.dtype)
            dtypes[dtype] = dtypes.get(dtype, 0) + weight.numel()
        summary = dict(weights=dtypes, mode=mode, shape=shape, batch_budget=count, estimate=per_image, missing_vae=missing_vae,
                       target=target, before=free, after=after, extra_mib=extra, actions=actions,
                       clip_before=before_clip, clip_after=_loaded(encoder, device),
                       model_before=before_model, model_after=_loaded(model, device),
                       elapsed=round(perf_counter() - t0, 5))
        logging.info("[SmartVAEMemory] %s", json.dumps(summary, ensure_ascii=False))
        status = "，".join(actions) or "保持驻留"
        text = (f"{status} · 可用 {free/MIB:.0f} → {after/MIB:.0f} MiB · 目标 {target/MIB:.0f} MiB"
                f" · 额外预留 {extra} MiB · 耗时 {summary['elapsed']:.3f} 秒")
        if after < target and mode == AUTO:
            text += " · 目标未满足，继续使用原生解码保护"
        return io.NodeOutput(samples, _MeasuredVAE(vae, key) if adaptive else vae, text, ui={"memory":[summary]})
