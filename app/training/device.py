"""Validate the requested training device (cpu / cuda / cuda:N).
"""


from __future__ import annotations

import logging

import torch

logger = logging.getLogger("backend_log")


def validate_device(device: str) -> str:
    """Validate device and log warning if unavailable."""
    if device == "cpu":
        logger.info("Using CPU.")
        return device

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Device '{device}' requested but CUDA is not available. "
            "Please check CUDA installation or use 'cpu'."
        )

    if ":" in device:
        try:
            gpu_index = int(device.split(":")[1])
            gpu_count = torch.cuda.device_count()
            if gpu_index >= gpu_count:
                logger.warning(
                    "Device '%s' requested but only %d GPU(s) found. Falling back to 'cuda:0'.",
                    device, gpu_count,
                )
                return "cuda:0"
        except ValueError:
            logger.warning("Invalid device format '%s'. Falling back to CPU.", device)
            return "cpu"

    logger.info("Using device: %s (%s)", device, torch.cuda.get_device_name(0))
    return device
