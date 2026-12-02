import torch
from torch import nn, math
import torch.nn.functional as F
from jaxtyping import Float
from typing import Tuple


class PatchEmbedding(nn.Module):

    def __init__(self, img_size: Tuple[int, int], d: int, patch_size: int = 16, in_channels: int = 3):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, d, kernel_size=patch_size, stride=patch_size)

        n = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)

    def forward(self, x: Float[torch.Tensor, "b c h w"]) -> Float[torch.Tensor, "b n d"]:
        x = self.proj(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        return x + self.pos


if __name__ == "__main__":
    e = PatchEmbedding(d=128, img_size=(28, 28), patch_size=4)
    x = torch.randn(32, 3, 28, 28)

    print(e(x).shape)
    print()
