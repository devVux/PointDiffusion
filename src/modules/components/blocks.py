import torch
from torch import nn
from jaxtyping import Float


class LinearBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.0,
        compile: bool = False,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: Float[torch.Tensor, "batch in_features"]) -> Float[torch.Tensor, "batch out_features"]:
        if x.ndim != 2 or x.shape[-1] != self.net[0].in_features:
            raise ValueError(
                f"LinearBlock expected shape (batch, {self.net[0].in_features}), got {tuple(x.shape)}"
            )

        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        pool_size: int = 2,
        compile: bool = False,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels,
                      kernel_size, padding=kernel_size // 2),
            nn.Sigmoid(),
            nn.AvgPool2d(pool_size),
        )

    def forward(self, x: Float[torch.Tensor, "batch in_channels height width"]) -> Float[torch.Tensor, "batch out_channels height width"]:
        conv = self.net[0]

        if x.ndim != 4 or x.shape[1] != conv.in_channels:
            raise ValueError(
                f"ConvBlock expected BCHW input with {conv.in_channels} channels, got {tuple(x.shape)}"
            )

        return self.net(x)


class Attention(nn.Module):

    def __init__(self, d: int, h: int = 1, bias: bool = False):
        super().__init__()

        assert isinstance(h, int) and h >= 1

        self.h = h
        self.d = d // h

        self.qkv = nn.Linear(d, 3 * d, bias=bias)

        self._scalar = math.sqrt(self.d)

    def forward(self, x: Float[torch.Tensor, "B T D"]) -> Float[torch.Tensor, "B T D"]:
        B, T, D = x.shape

        q, k, v = torch.chunk(self.qkv(x), 3, dim=-1)

        Q, K, V = (
            t.view(B, T, self.h, self.d).transpose(1, 2)
            for t in (q, k, v)
        )

        A = (Q @ K.transpose(-2, -1)) / self._scalar
        A = F.softmax(A, dim=-1)

        return (A @ V).transpose(1, 2).reshape(B, T, D)


class TransformerBlock(nn.Module):

    def __init__(self, d: int, h: int):
        super().__init__()

        self.attention = Attention(d, h)
        self.layerNorm1 = nn.LayerNorm([d])

        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )
        self.layerNorm2 = nn.LayerNorm([d])

    def forward(self, x: Float[torch.Tensor, "B T D"]) -> Float[torch.Tensor, "B T D"]:
        x = x + self.attention(self.layerNorm1(x))
        return x + self.mlp(self.layerNorm2(x))


if __name__ == "__main__":
    x = torch.randn(32, 10, 128)
    a = Attention(128, 2)

    print(a(x).shape)
