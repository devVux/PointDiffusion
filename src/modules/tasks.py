
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy
from torchmetrics.regression import MeanAbsoluteError

from src.modules.backbones.dense_net import DenseNetWithSkip

OptimizerFactory = Callable[[Iterable[torch.Tensor]], torch.optim.Optimizer]
SchedulerFactory = Callable[[torch.optim.Optimizer], Any]


class TaskModule(LightningModule):
    """Shared optimizer, scheduler, and compile behavior for task implementations."""

    def __init__(
        self,
        optimizer_factory: OptimizerFactory,
        scheduler_factory: Optional[SchedulerFactory] = None,
        scheduler_monitor: Optional[str] = None,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        self.scheduler_monitor = scheduler_monitor

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.optimizer_factory(params=self.parameters())
        if self.scheduler_factory is None:
            return {"optimizer": optimizer}

        scheduler_config: Dict[str, Any] = {
            "scheduler": self.scheduler_factory(optimizer=optimizer),
            "interval": "epoch",
            "frequency": 1,
        }

        if self.scheduler_monitor is not None:
            scheduler_config["monitor"] = self.scheduler_monitor

        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}


class NoiseInjector:

    def __init__(
        self,
        noise_steps=1000,
        beta_start=1e-4,
        beta_end=0.02,
    ):
        self.beta = torch.linspace(beta_start, beta_end, noise_steps)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    @property
    def steps(self):
        return len(self.beta)

    def apply(self, x, t):
        shape = (-1,) + (1,) * (x.dim() - 1)

        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t]).view(shape)
        sqrt_one_minus_alpha_hat = torch.sqrt(
            1 - self.alpha_hat[t]).view(shape)

        eps = torch.randn_like(x)

        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * eps, eps


class Diffusion(TaskModule):

    def __init__(
        self,
        injector: NoiseInjector,
        embedder: Callable,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        optimizer_factory: OptimizerFactory,
        scheduler_factory: Optional[SchedulerFactory] = None,
        scheduler_monitor: Optional[str] = None,
    ) -> None:
        super().__init__(
            optimizer_factory,
            scheduler_factory,
            scheduler_monitor,
        )

        self.save_hyperparameters(logger=False, ignore=[
                                  "embedder", "encoder", "decoder"])

        self.injector = injector
        self.embedder = embedder
        self.encoder = DenseNetWithSkip(848, 784, hidden_features=1024)
        self.decoder = DenseNetWithSkip(848, 784, hidden_features=1024)

        self.criterion = torch.nn.MSELoss()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

    def forward(self, x, t):
        x = x.view(x.size(0), -1)
        t_emb = self.embedder(t)
        z = self.encoder(torch.cat([x, t_emb], dim=1))
        return self.decoder(torch.cat([z, t_emb], dim=1))

    def model_step(self, x):
        B = x.shape[0]

        t = torch.randint(1, self.injector.steps, (B,), device=x.device)
        x_t, noise = self.injector.apply(x, t)
        noise_hat = self.forward(x_t, t).reshape_as(x)

        return self.criterion(noise_hat, noise)

    def on_train_start(self) -> None:
        self.val_loss.reset()

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        loss = self.model_step(batch[0])

        self.train_loss(loss)

        self.log("train/loss", self.train_loss,
                 on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> None:
        loss = self.model_step(batch[0])

        self.val_loss(loss)

        self.log("val/loss", self.val_loss, on_step=False,
                 on_epoch=True, prog_bar=True)

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> None:
        loss = self.model_step(batch[0])

        self.test_loss(loss)

        self.log("test/loss", self.test_loss, on_step=False,
                 on_epoch=True, prog_bar=True)
