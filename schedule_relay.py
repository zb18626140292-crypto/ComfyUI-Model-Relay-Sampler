import time

import torch

import comfy.model_management
import comfy.samplers
import comfy.utils
from comfy_execution.graph_utils import GraphBuilder

from .model_relay_sampler import (
    CATEGORY,
    LOGGER,
    MEMORY_MODES,
    _actual_step_sigmas,
    _check_compatibility,
    _execution_result,
    _format_signature,
    _independent_stage_inputs,
    _log_stage_timing,
    _payload_sigmas,
    _prepare_first_stage_vram,
    _random_noise,
    _sample_stage,
    _should_offload,
    _sigma_payload,
    _single_frame_noise_mask,
    _unload_stage_model,
    _upscale_latent_if_needed,
)


RESIZE_METHODS = ("bicubic", "bilinear", "area", "lanczos", "nearest-exact")
SCHEDULE_SAMPLERS = tuple(
    sampler for sampler in comfy.samplers.KSampler.SAMPLERS if sampler not in ("dpm_fast", "dpm_adaptive")
)


def _native_sigmas(model, steps, sampler, scheduler, denoise=1.0):
    return comfy.samplers.KSampler(
        model, steps, comfy.model_management.intermediate_device(),
        sampler=sampler, scheduler=scheduler, denoise=denoise,
    ).sigmas


def _check_image_latent(samples, signature, label):
    if samples.is_nested:
        raise ValueError(f"{label}不支持嵌套 latent。")
    rank = signature["dimensions"] + 2
    if samples.ndim != rank or (rank == 5 and samples.shape[2] != 1) or samples.shape[1] != signature["channels"]:
        raise ValueError(
            f"{label}需要 {signature['channels']} 通道的图像 latent，实际形状 {tuple(samples.shape)}。"
        )


def _target_size(width, height, current_width, current_height, multiple):
    if width % multiple or height % multiple:
        raise ValueError(f"目标宽高需是 {multiple} 的倍数，填 0 可自动计算。")
    auto_width = current_width * height / current_height if height else current_width
    auto_height = current_height * width / current_width if width else current_height
    width = width or max(multiple, round(auto_width / multiple) * multiple)
    height = height or max(multiple, round(auto_height / multiple) * multiple)
    return width, height


def _bridge_latent(first_result, first_format, second_format, vae_1, vae_2,
                   final_width, final_height, method, model):
    samples = first_result["samples"]
    _check_image_latent(samples, first_format, "一采输出")
    output = {key: first_result[key] for key in ("batch_index", "noise_mask") if key in first_result}
    if vae_1 is None:
        ratio = second_format["spatial_ratio"]
        width, height = _target_size(
            final_width, final_height, samples.shape[-1] * ratio, samples.shape[-2] * ratio, ratio,
        )
        if method == "lanczos" and (width, height) != (samples.shape[-1] * ratio, samples.shape[-2] * ratio):
            raise ValueError("latent 缩放请用 bicubic 等方式。Lanczos 需要连接两个 VAE 做图像缩放。")
        output["samples"], _ = _upscale_latent_if_needed(samples, model, width, height, method)
        return output

    pixels = vae_1.decode(samples)
    if pixels.ndim == 5 and pixels.shape[1] == 1:
        pixels = pixels[:, 0]
    if pixels.ndim != 4 or pixels.shape[0] != samples.shape[0]:
        raise ValueError(f"VAE 一需解码为图像批次 [B,H,W,C]，实际形状 {tuple(pixels.shape)}。")
    current_height, current_width = pixels.shape[1:3]
    width, height = _target_size(final_width, final_height, current_width, current_height,
                                 second_format["spatial_ratio"])
    if (width, height) != (current_width, current_height):
        channels = pixels.shape[-1]
        image = pixels.movedim(-1, 1)
        if channels == 1 and method == "lanczos":
            image = image.expand(-1, 3, -1, -1)
        pixels = comfy.utils.common_upscale(image, width, height, method, "disabled")[:, :channels].movedim(1, -1)
    pixels = pixels[:, :, :, :3]
    if vae_2.latent_dim == 3 and not vae_2.not_video and pixels.shape[0] > 1:
        # Video-backed VAEs would otherwise treat a batch of images as frames.
        encoded = torch.cat([vae_2.encode(image) for image in pixels.split(1)], dim=0)
    else:
        encoded = vae_2.encode(pixels)
    if second_format["dimensions"] == 3 and encoded.ndim == 4:
        encoded = encoded.unsqueeze(2)
    if second_format["dimensions"] == 2 and encoded.ndim == 5 and encoded.shape[2] == 1:
        encoded = encoded.squeeze(2)
    output["samples"] = encoded
    _check_image_latent(output["samples"], second_format, "VAE 二输出")
    ratio = second_format["spatial_ratio"]
    if output["samples"].shape[0] != samples.shape[0] or output["samples"].shape[-2:] != (height // ratio, width // ratio):
        raise ValueError(f"VAE 二编码尺寸与模型二格式不一致，目标像素尺寸为 {width}×{height}。")
    LOGGER.info("Model Relay VAE bridge: %dx%d / %d channels -> %dx%d / %d channels",
                current_width, current_height, first_format["channels"], width, height, second_format["channels"])
    return output


class _ModelRelayScheduleSecondStage:
    DEV_ONLY = True
    CATEGORY = "_internal/model_relay"
    FUNCTION = "sample"
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "previous_model": ("MODEL",),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "first_result": ("LATENT",), "sigmas": ("SIGMAS",), "seed": ("INT",),
            "cfg": ("FLOAT",), "sampler_name": (SCHEDULE_SAMPLERS,),
            "memory_mode": (MEMORY_MODES,), "offload": ("BOOLEAN",),
            "final_width": ("INT",), "final_height": ("INT",), "resize_method": (RESIZE_METHODS,),
        }, "optional": {"vae_1": ("VAE",), "vae_2": ("VAE",)}}

    def sample(self, model, previous_model, positive, negative, first_result, sigmas, seed, cfg,
               sampler_name, memory_mode, offload, final_width, final_height, resize_method,
               vae_1=None, vae_2=None):
        started = time.perf_counter()
        if memory_mode == "vram_saver":
            _prepare_first_stage_vram(memory_mode, model)
        elif _should_offload([{"model": previous_model}, {"model": model}], 0, memory_mode, False):
            _unload_stage_model(previous_model)
        first_format, second_format = map(_format_signature, (previous_model, model))
        output = _bridge_latent(first_result, first_format, second_format, vae_1, vae_2,
                                final_width, final_height, resize_method, model)
        bridge_seconds = time.perf_counter() - started
        if "noise_mask" in output:
            output["noise_mask"] = _single_frame_noise_mask(output["noise_mask"], output["samples"])
        stage_stats = {"steps": 0, "forward_calls": 0, "cfg": cfg}
        stage_started = time.perf_counter()
        try:
            output["samples"] = _sample_stage(
                model, positive, negative, cfg, sampler_name, _payload_sigmas(sigmas),
                output["samples"], _random_noise(output, seed), output.get("noise_mask"), seed, stage_stats,
            )
        finally:
            stage_stats["seconds"] = time.perf_counter() - stage_started
            _log_stage_timing(2, model, stage_stats["seconds"], offload)
            if offload:
                _unload_stage_model(model)
        return _execution_result((output,), {
            "stages": [stage_stats], "stage_number_start": 2,
            "timings": {"upscale_seconds": bridge_seconds},
            "total_seconds": time.perf_counter() - started,
        }, model)


class ModelRelaySamplerDualSchedule:
    CATEGORY = CATEGORY
    FUNCTION = "sample"
    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("二采输出", "一采去噪预测")
    DESCRIPTION = (
        "各自生成完整 sigma 曲线。一采执行前 N 步，二采从指定的步索引到结束。"
        "用一采去噪预测重新加噪进入二采，二采重绘强度可单独调整。"
        "两个 VAE 同时连接时，先解码、按目标尺寸缩放、再用二采 VAE 编码。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        def steps(default, label, minimum=1):
            return "INT", {"default": default, "min": minimum, "max": 10000, "display_name": label}

        def scheduler(label):
            return comfy.samplers.KSampler.SCHEDULERS, {"default": "simple", "display_name": label}

        def dimension(label):
            return "INT", {"default": 0, "min": 0, "max": 16384, "step": 8, "display_name": label}

        def stage_inputs(key, label):
            fields = _independent_stage_inputs(key, label)
            name = f"{key}_sampler"
            fields[name] = SCHEDULE_SAMPLERS, fields[name][1]
            return fields

        return {"required": {
            **stage_inputs("stage_one", "模型一"),
            "stage_one_total_steps": steps(50, "一采总步数"),
            "stage_one_run_steps": steps(10, "一采执行步数"),
            "stage_one_scheduler": scheduler("一采调度器"),
            **stage_inputs("stage_two", "模型二"),
            "stage_two_total_steps": steps(8, "二采总步数"),
            "stage_two_start_at_step": steps(2, "二采起始步索引（从 0 数）", minimum=0),
            "stage_two_scheduler": scheduler("二采调度器"),
            "latent_image": ("LATENT", {"display_name": "一采输入 latent"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                             "control_after_generate": True, "display_name": "种子"}),
            "memory_mode": (MEMORY_MODES, {"default": "auto_balance", "display_name": "显存模式"}),
            "final_width": dimension("目标宽度（0 自动）"),
            "final_height": dimension("目标高度（0 自动）"),
            "resize_method": (RESIZE_METHODS, {"default": "bicubic", "display_name": "缩放算法"}),
        }, "optional": {
            "vae_1": ("VAE", {"display_name": "VAE 一（解码）"}),
            "vae_2": ("VAE", {"display_name": "VAE 二（编码）"}),
            "stage_two_denoise": ("FLOAT", {
                "default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01,
                "display_name": "二采重绘强度",
                "tooltip": "降低二采起始噪声，保留一采画面。仍按二采总步数生成曲线，再按起始步索引截取。",
            }),
        }, "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    def sample(self, stage_one_total_steps, stage_one_run_steps, stage_two_total_steps,
               stage_two_start_at_step, stage_one_scheduler, stage_two_scheduler,
               stage_one_model, stage_two_model, stage_one_cfg, stage_two_cfg,
               stage_one_sampler, stage_two_sampler, seed, memory_mode,
               final_width, final_height, resize_method, dynprompt, unique_id,
               vae_1=None, vae_2=None, stage_two_denoise=1.0, **inputs):
        if not 1 <= stage_one_run_steps <= stage_one_total_steps:
            raise ValueError("一采执行步数必须在 1 到一采总步数之间。")
        if not 0 <= stage_two_start_at_step < stage_two_total_steps:
            raise ValueError("二采起始步索引必须小于二采总步数。")
        if not 0.01 <= stage_two_denoise <= 1.0:
            raise ValueError("二采重绘强度必须在 0.01 到 1.0 之间。")
        if (vae_1 is None) != (vae_2 is None):
            raise ValueError("请同时连接 VAE 一和 VAE 二。")
        models = (stage_one_model, stage_two_model)
        formats = tuple(map(_format_signature, models))
        samples = inputs["latent_image"]["samples"]
        if (any(signature["dimensions"] not in (2, 3) for signature in formats)
                or samples.is_nested or samples.ndim not in (4, 5)
                or (samples.ndim == 5 and (samples.shape[2] != 1 or formats[0]["dimensions"] != 3))):
            raise ValueError("独立时间表接力支持单帧图像 latent，不支持视频序列。")
        if samples.shape[1] != formats[0]["channels"] and torch.count_nonzero(samples):
            raise ValueError(f"一采图像 latent 有 {samples.shape[1]} 通道，模型一需要 {formats[0]['channels']} 通道。")
        if vae_1 is None:
            _check_compatibility(models, "same_latent_format")
        else:
            for index, (vae, ratio, signature) in enumerate(zip(
                    (vae_1, vae_2), (vae_1.spacial_compression_decode(), vae_2.spacial_compression_encode()), formats), 1):
                if vae.latent_channels != signature["channels"] or ratio != signature["spatial_ratio"]:
                    raise ValueError(f"VAE {index} 的通道数或空间比例与模型 {index} 不匹配。")
        multiple = formats[1]["spatial_ratio"]
        if final_width % multiple or final_height % multiple:
            raise ValueError(f"目标宽高需是 {multiple} 的倍数，填 0 可自动计算。")

        first_plan = _native_sigmas(stage_one_model, stage_one_total_steps, stage_one_sampler, stage_one_scheduler)
        second_plan = _native_sigmas(stage_two_model, stage_two_total_steps, stage_two_sampler,
                                     stage_two_scheduler, denoise=stage_two_denoise)
        first = _actual_step_sigmas(first_plan, stage_one_run_steps, "一采 SIGMAS")
        second = _actual_step_sigmas(second_plan[stage_two_start_at_step:],
                                     stage_two_total_steps - stage_two_start_at_step, "二采 SIGMAS")
        stages = [{"model": model} for model in models]
        LOGGER.info("Model Relay schedules: A %s steps [0,%d)/%d (sigma %.6f -> %.6f); "
                    "B %s steps [%d,%d)/%d (sigma %.6f -> %.6f, denoise %.3f); VAE bridge=%s",
                    type(stage_one_model.model).__name__, stage_one_run_steps, stage_one_total_steps, first[0], first[-1],
                    type(stage_two_model.model).__name__, stage_two_start_at_step, stage_two_total_steps,
                    stage_two_total_steps, second[0], second[-1], stage_two_denoise, vae_1 is not None)
        raw = dynprompt.get_node(unique_id)["inputs"]
        graph = GraphBuilder()
        stage_one = graph.node(
            "ModelRelaySamplerFirstStage", id="first", model=raw["stage_one_model"],
            positive=raw["stage_one_positive"], negative=raw["stage_one_negative"], latent_image=raw["latent_image"],
            sigmas=_sigma_payload(first), cfg=stage_one_cfg, sampler_name=stage_one_sampler, seed=seed,
            memory_mode=memory_mode, offload=_should_offload(stages, 0, memory_mode, False), denoised_output=True,
        )
        vaes = {"vae_1": raw["vae_1"], "vae_2": raw["vae_2"]} if vae_1 is not None else {}
        stage_two = graph.node(
            "ModelRelayScheduleSecondStage", id="second", model=raw["stage_two_model"],
            previous_model=raw["stage_one_model"], first_result=stage_one.out(0),
            positive=raw["stage_two_positive"], negative=raw["stage_two_negative"], sigmas=_sigma_payload(second),
            cfg=stage_two_cfg, sampler_name=stage_two_sampler, seed=seed, memory_mode=memory_mode,
            offload=_should_offload(stages, 1, memory_mode, False),
            final_width=final_width, final_height=final_height, resize_method=resize_method, **vaes,
        )
        return {"result": (stage_two.out(0), stage_one.out(0)), "expand": graph.finalize()}
