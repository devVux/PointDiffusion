import copy
import torch
from torch import nn
import torch.nn.functional as F
from jaxtyping import Float

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.modules.components.blocks import TransformerBlock, LinearBlock  # noqa
from src.modules.embeddings import PatchEmbedding  # noqa


class TransformerEncoder(nn.Module):

    def __init__(self, embedder: nn.Module, block: nn.Module, n: int):
        super().__init__()

        self.embedder = embedder
        self.blocks = nn.Sequential(*[copy.deepcopy(block) for _ in range(n)])

    def forward(self, x: Float[torch.Tensor, "B C H W"]) -> Float[torch.Tensor, "B T D"]:
        return self.blocks(self.embedder(x))


if __name__ == "__main__":
    embedder = PatchEmbedding((28, 28), 128, patch_size=4, in_channels=1)
    block = TransformerBlock(128, 1)
    enc = TransformerEncoder(embedder, block, n=4)
    mlp = LinearBlock(50 * 128, 10)

    x = torch.randint(0, 1, (32, 1, 28, 28), dtype=torch.float)
    x = enc(x)
    x = nn.Flatten()(x)

    y = mlp(x)
    print(F.softmax(y, dim=-1))
    print()
