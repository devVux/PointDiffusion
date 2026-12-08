import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)  # noqa

import torch
import matplotlib.pyplot as plt
from src.data.mnist_datamodule import *
from src.modules.tasks import NoiseInjector

d = MNISTDataModuleTest()
d.setup()
loader = d.train_dataloader()
n = NoiseInjector(noise_steps=15, beta_start=0.1, beta_end=0.5)

x, y = next(iter(loader))
img = x[0].squeeze()

T = 15
batch = img.unsqueeze(0).repeat(T, 1, 1)
t = torch.arange(T)
noisy, _ = n.apply(batch, t)

fig, axes = plt.subplots(1, T + 1, figsize=(2 * (T + 1), 2.5))
axes[0].imshow(img, cmap="gray")
axes[0].set_title("original")
for i in range(T):
    axes[i + 1].imshow(noisy[i], cmap="gray")
    axes[i + 1].set_title(f"t={i}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
