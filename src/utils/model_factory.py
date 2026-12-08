"""Shared Hydra construction for the configured model and task."""

from functools import partial
from typing import cast

import hydra
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf
from torch import nn
import torch
from torch import math


def time_embedding(time_dim, t):
    half = time_dim // 2
    freqs = torch.exp(-math.log(10000) *
                      torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


def instantiate_task(cfg: DictConfig) -> LightningModule:

    encoder = hydra.utils.instantiate(cfg.model.encoder)
    decoder = hydra.utils.instantiate(cfg.model.decoder)

    optimizer_factory = hydra.utils.instantiate(cfg.optimizer)

    scheduler_factory = None
    scheduler_monitor = None
    if cfg.get("scheduler") is not None:
        scheduler_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.scheduler, resolve=True)
        )
        scheduler_monitor = scheduler_cfg.pop("monitor", None)
        scheduler_factory = hydra.utils.instantiate(scheduler_cfg)

    return cast(
        LightningModule,
        hydra.utils.instantiate(
            cfg.task,
            embedder=partial(time_embedding, 64),
            encoder=encoder,
            decoder=decoder,
            optimizer_factory=optimizer_factory,
            scheduler_factory=scheduler_factory,
            scheduler_monitor=scheduler_monitor,
        ),
    )
