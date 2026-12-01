"""Small transformer classifiers with tied and untied block applications."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    seq_len: int
    num_classes: int
    width: int
    heads: int
    ff_width: int
    position_encoding: Literal["learned", "sinusoidal"] = "learned"

    def __post_init__(self) -> None:
        sizes = (
            self.vocab_size,
            self.seq_len,
            self.num_classes,
            self.width,
            self.heads,
            self.ff_width,
        )
        if any(size < 1 for size in sizes) or self.width % self.heads:
            raise ValueError(
                "Model dimensions must be positive and width divisible by heads"
            )
        if self.position_encoding not in {"learned", "sinusoidal"}:
            raise ValueError("Unknown positional encoding")


@dataclass(frozen=True)
class ModelOutput:
    logits: Tensor
    # One detached [batch, sequence, width] tensor per completed block application.
    states: tuple[Tensor, ...] = ()


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward sublayers with residuals."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.attn_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.attn_out = nn.Linear(config.width, config.width)
        self.ff_norm = nn.LayerNorm(config.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.width, config.ff_width),
            nn.GELU(),
            nn.Linear(config.ff_width, config.width),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attn_norm(hidden))
        qkv = qkv.view(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + self.attn_out(attended)
        return hidden + self.feed_forward(self.ff_norm(hidden))


class TransformerClassifier(nn.Module):
    """Apply one reused block or a stack of independent copies."""

    def __init__(self, config: ModelConfig, *, depth: int, shared: bool) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be positive")
        self.config = config
        self.depth = depth
        self.shared = shared
        self.source_embedding = nn.Embedding(config.vocab_size, config.width)
        self.destination_embedding = nn.Embedding(config.vocab_size, config.width)
        if config.position_encoding == "learned":
            self.position = nn.Parameter(torch.empty(config.seq_len, config.width))
            nn.init.normal_(self.position, std=0.02)
        else:
            positions = torch.arange(config.seq_len, dtype=torch.float32).unsqueeze(1)
            frequencies = 10_000 ** (-torch.arange(0, config.width, 2) / config.width)
            angles = positions * frequencies
            encoding = torch.empty(config.seq_len, config.width)
            encoding[:, 0::2] = angles.sin()
            encoding[:, 1::2] = angles[:, : config.width // 2].cos()
            self.register_buffer("position", encoding)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(1 if shared else depth)
        )
        self.output_norm = nn.LayerNorm(config.width)
        self.classifier = nn.Linear(config.width, config.num_classes)

    def forward(
        self,
        tokens: Tensor,
        *,
        loops: int | None = None,
        capture: bool = False,
    ) -> ModelOutput:
        """Read the last position after the selected number of block applications."""
        min_length = (
            self.config.seq_len if self.config.position_encoding == "learned" else 1
        )
        if (
            tokens.ndim != 3
            or not min_length <= tokens.shape[1] <= self.config.seq_len
            or tokens.shape[2] != 2
        ):
            raise ValueError(
                f"Expected tokens of shape [batch, length, 2] with length "
                f"in [{min_length}, {self.config.seq_len}]"
            )
        if loops is not None and (
            not self.shared or type(loops) is not int or loops < 1
        ):
            raise ValueError("loops must be a positive integer on the shared model")
        applications = self.depth if loops is None else loops
        hidden = (
            self.source_embedding(tokens[..., 0])
            + self.destination_embedding(tokens[..., 1])
            + self.position[: tokens.shape[1]]
        )
        states: list[Tensor] = []
        for index in range(applications):
            block = self.blocks[0 if self.shared else index]
            hidden = block(hidden)
            if capture:
                states.append(hidden.detach())
        logits = self.classifier(self.output_norm(hidden[:, -1]))
        return ModelOutput(logits, tuple(states))


def estimated_forward_flops(
    config: ModelConfig, applications: int, *, seq_len: int | None = None
) -> int:
    """Dense matrix-multiply FLOPs per example, with multiply-add counted as two."""
    length = config.seq_len if seq_len is None else seq_len
    width, ff_width = config.width, config.ff_width
    attention_projections = 4 * length * width * width
    attention_scores_and_values = 2 * length * length * width
    feed_forward = 2 * length * width * ff_width
    classifier = width * config.num_classes
    return 2 * (
        applications
        * (attention_projections + attention_scores_and_values + feed_forward)
        + classifier
    )
